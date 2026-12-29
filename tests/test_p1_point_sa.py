"""P1 point-token self-attention + multi-layer instance decoder sanity + ONNX parity check."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_mh_irls import (
    FrustumDenseFusionPlaneNetV3MH,
    InstanceDecoderBlock,
    InstanceHeadV3MHONNXWrapper,
    PointTokenSelfAttention,
)


def test_point_sa_unit() -> None:
    torch.manual_seed(0)
    sa = PointTokenSelfAttention(d_model=128, num_heads=4, num_layers=2, dropout=0.0).train()
    B, N = 3, 256
    f_geo = torch.randn(B, 128, N)
    f_img = torch.randn(B, 32, N)
    pt_valid = torch.ones(B, N)
    pt_valid[1] = 0.0            # 整实例无效
    pt_valid[2, 128:] = 0.0      # 半实例无效

    with torch.no_grad():
        nn.init.normal_(sa.out_proj.weight, std=0.02)  # 打破零初始化，否则输出恒为 0
        out = sa(f_geo, f_img, pt_valid)
    assert torch.isfinite(out).all()
    assert out.shape == f_geo.shape
    # 无效点方向输出必须为 0（不污染下游）
    assert float(out[1].abs().max()) == 0.0, "all-invalid instance should give exact zero"
    assert float(out[2, :, 128:].abs().max()) == 0.0, "invalid points should give exact zero"
    assert float(out[2, :, :128].abs().max()) > 0.0
    print(f"  [PASS] point_sa unit: finite, invalid points = 0, valid points nonzero, shape={tuple(out.shape)}")

    # 反向梯度：只经过有效点，有限且非零
    f_geo2 = f_geo.clone().requires_grad_(True)
    sa.train()
    out2 = sa(f_geo2, f_img, pt_valid)
    out2[0].sum().backward()
    assert torch.isfinite(f_geo2.grad).all() and float(f_geo2.grad.abs().max()) > 0
    print("  [PASS] point_sa backward finite & nonzero")

    # 零初始化输出层：训练起点应等价于旧模型（残差项恒为 0）
    torch.manual_seed(0)
    sa0 = PointTokenSelfAttention(d_model=128, num_heads=4, num_layers=2, dropout=0.0).eval()
    with torch.no_grad():
        o0 = sa0(f_geo, f_img, pt_valid)
    assert float(o0.abs().max()) == 0.0, "out_proj zero-init should yield identity residual"
    print("  [PASS] zero-init out_proj -> residual identity at init")


def test_decoder_block_unit() -> None:
    torch.manual_seed(1)
    blk = InstanceDecoderBlock(dim=256, num_heads=4).eval()
    M = 6
    x = torch.randn(M, 256)
    wls_cond = torch.randn(M, 7)
    p_init = torch.randn(M, 3)
    img_idx = torch.tensor([0, 0, 1, 1, 2, 2])

    with torch.no_grad():
        y = blk(x, wls_cond, p_init, img_idx)
    assert y.shape == x.shape and torch.isfinite(y).all()
    # 复位残差：block 输出 y = x + delta；delta 应有限
    assert float((y - x).abs().max()) > 0.0
    print(f"  [PASS] decoder block unit: finite, shape={tuple(y.shape)}")

    # 不同光照（img_idx 全不同）下同帧掩码不应产生 NaN
    img_idx2 = torch.arange(M)
    with torch.no_grad():
        y2 = blk(x, wls_cond, p_init, img_idx2)
    assert torch.isfinite(y2).all()
    print("  [PASS] decoder block all-distinct frames finite")


def test_full_model_onnx() -> None:
    torch.manual_seed(2)
    model = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=False, use_inter_ctx=True,
        use_point_sa=True, ctx_layers=2,
    ).eval()
    wrapper = InstanceHeadV3MHONNXWrapper(model.inst_head).eval()
    with tempfile.TemporaryDirectory() as td:
        head_onnx = os.path.join(td, "p1_head.onnx")
        d_feat = torch.randn(4, 32, 90, 160)
        d_pf = torch.randn(4, 256, 12) * 0.2
        d_uv = torch.rand(4, 256, 1, 2) * 1.6 - 0.8
        d_pv = torch.ones(4, 256)
        d_pv[0] = 0.0
        d_rg = torch.rand(4, 8, 8, 2) * 1.4 - 0.7
        d_rm = torch.ones(4, 1, 8, 8)
        d_rm[1] = 0.0
        d_R = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
        d_rc = torch.tensor([[0.0, 0.0, 1.0]]).repeat(4, 1)
        d_zi = torch.full((4,), 3.0)

        args = (d_feat, d_pf, d_uv, d_pv, d_rg, d_rm, d_R, d_rc, d_zi)
        names = ["feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask",
                 "R_frustum", "r_c", "z_init"]
        out_names = ["n_cam", "z_c", "valid_logit", "alpha"]
        torch.onnx.export(
            wrapper, args, head_onnx,
            input_names=names, output_names=out_names,
            dynamic_axes={k: {0: "M"} for k in names + out_names},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        with torch.no_grad():
            pt_out = [t.numpy() for t in wrapper(*args)]
        sess = ort.InferenceSession(head_onnx, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, dict(zip(names, [a.numpy() for a in args])))
        max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))
        assert all(np.isfinite(x).all() for x in ort_out) and max_err < 1e-4
        print(f"  [PASS] P1 ONNX Opset-17 export parity: max_abs_err={max_err:.2e}")


if __name__ == "__main__":
    test_point_sa_unit()
    test_decoder_block_unit()
    test_full_model_onnx()
    print("\nP1 POINT-SA + DECODER TESTS PASSED!")
