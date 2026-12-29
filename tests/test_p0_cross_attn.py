"""P0 CrossModalCrossAttention sanity + ONNX parity check (no dataset needed)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch.nn as nn
import onnxruntime as ort
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_mh_irls import (
    CrossModalCrossAttention,
    FrustumDenseFusionPlaneNetV3MH,
    InstanceHeadV3MHONNXWrapper,
)


def test_cross_attn_unit() -> None:
    torch.manual_seed(0)
    ca = CrossModalCrossAttention(q_dim=128, kv_dim=32, num_heads=4, pe_dim=4).train()
    B, N = 3, 256
    f_geo = torch.randn(B, 128, N)
    roi_feat = torch.randn(B, 32, 8, 8)
    roi_mask = torch.ones(B, 1, 8, 8)
    roi_mask[1] = 0.0  # all-masked RoI must give exact zero, no NaN
    roi_mask[2, :, :, 4:] = 0.0  # half-masked
    with torch.no_grad():
        nn.init.normal_(ca.proj[0].weight, std=0.02)  # 打破零初始化，否则输出恒为 0

    with torch.no_grad():
        ca(f_geo, roi_feat, roi_mask)  # 随机化 BN 统计
    ca.eval()
    with torch.no_grad():
        out = ca(f_geo, roi_feat, roi_mask)
    assert torch.isfinite(out).all()
    assert float(out[1].abs().max()) == 0.0
    assert float(out[2].abs().max()) > 0.0
    print(f"  [PASS] cross-attn unit: finite, all-mask=0, half-mask nonzero, shape={tuple(out.shape)}")

    # gradient flow
    f_geo2 = f_geo.clone().requires_grad_(True)
    out2 = ca(f_geo2, roi_feat, roi_mask)
    out2.sum().backward()
    assert torch.isfinite(f_geo2.grad).all() and float(f_geo2.grad.abs().max()) > 0
    print("  [PASS] cross-attn backward finite & nonzero")

    # zero-init: at init output must be exactly 0 (residual identity)
    ca0 = CrossModalCrossAttention(q_dim=128, kv_dim=32, num_heads=4, pe_dim=4).eval()
    with torch.no_grad():
        o0 = ca0(f_geo, roi_feat, roi_mask)
    assert float(o0.abs().max()) == 0.0, "proj zero-init should yield identity"
    print("  [PASS] zero-init proj -> residual identity at init")


def test_full_model_onnx() -> None:
    torch.manual_seed(1)
    model = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=False, use_inter_ctx=True, use_cross_attn=True
    ).eval()
    wrapper = InstanceHeadV3MHONNXWrapper(model.inst_head).eval()
    with tempfile.TemporaryDirectory() as td:
        head_onnx = os.path.join(td, "p0_head.onnx")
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
        torch.onnx.export(
            wrapper, args, head_onnx,
            input_names=["feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"],
            output_names=["n_cam", "z_c", "valid_logit", "alpha"],
            dynamic_axes={k: {0: "M"} for k in [
                "feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask",
                "R_frustum", "r_c", "z_init", "n_cam", "z_c", "valid_logit", "alpha",
            ]},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        with torch.no_grad():
            pt_out = [t.numpy() for t in wrapper(*args)]
        sess = ort.InferenceSession(head_onnx, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, dict(zip(
            ["feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"],
            [a.numpy() for a in args],
        )))
        max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))
        assert all(np.isfinite(x).all() for x in ort_out) and max_err < 1e-4
        print(f"  [PASS] P0 ONNX Opset-17 export parity: max_abs_err={max_err:.2e}")


if __name__ == "__main__":
    test_cross_attn_unit()
    test_full_model_onnx()
    print("\nP0 CROSS-ATTN TESTS PASSED!")
