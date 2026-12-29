"""P2 LearnedPlanQuerySolver sanity + ONNX parity check (no dataset needed)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import onnxruntime as ort

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_mh_irls import (
    FrustumDenseFusionPlaneNetV3MH,
    InstanceHeadV3MHONNXWrapper,
    LearnedPlanQuerySolver,
)


def _dummy_inputs(B=3, N=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(B, N, 3, generator=g) * 0.3
    # 平面上的点：z = 0.2x - 0.1y + 2.0 附近 + 噪声
    p[:, :, 2] = 0.2 * p[:, :, 0] - 0.1 * p[:, :, 1] + 2.0 + 0.01 * torch.randn(B, N, generator=g)
    pv = torch.ones(B, N)
    pv[1] = 0.0
    wl = torch.randn(B, N, generator=g)
    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    rc = torch.tensor([[0.0, 0.0, 1.0]]).repeat(B, 1)
    zi = torch.full((B,), 2.0)
    return p, pv, wl, R, rc, zi


def test_solver_forward_unit():
    torch.manual_seed(0)
    solver = LearnedPlanQuerySolver(k_queries=16).eval()
    p, pv, wl, R, rc, zi = _dummy_inputs()
    with torch.no_grad():
        out = solver(p, pv, wl, R, rc, zi)
    assert torch.isfinite(out["n_cam_wls"]).all()
    assert out["n_cam_wls"].shape == (3, 3)
    assert out["query_scores"].shape == (3, 16)
    assert out["query_probs"].shape == (3, 16)
    assert out["query_valid"].shape == (3, 16)
    # probs 应归一化
    assert torch.allclose(out["query_probs"].sum(dim=-1), torch.ones(3), atol=1e-4)
    print("  [PASS] P2 solver forward finite & shapes OK")

    # kappa=0 initial → every query's weight field identical to w_sem → 1 个不同的假设
    kappa0 = solver.kappa
    assert float(kappa0.abs().max()) == 0.0
    print("  [PASS] kappa init = 0 (all queries start as w_sem duplicates)")

    # 平面拟合：w_sem 均匀时 WLS 应恢复 z=0.2x-0.1y+2.0 附近的平面（法向接近 (0,0,-1) 的翻转规则）
    assert out["n_cam_wls"].abs().sum(dim=-1).min() > 0.5
    print("  [PASS] n_cam_wls nonzero")


def test_solver_gt_cost_and_grad():
    torch.manual_seed(1)
    solver = LearnedPlanQuerySolver(k_queries=16).train()
    p, pv, wl, R, rc, zi = _dummy_inputs()
    # 让 kappa 非零，使 query 权重场真正分化
    with torch.no_grad():
        solver.kappa.fill_(2.0)
    gt = {"a": torch.full((3,), 0.2), "b": torch.full((3,), -0.1), "c": torch.full((3,), 2.0)}
    out = solver(p, pv, wl, R, rc, zi, gt_plane=gt)
    assert "query_gt_cost" in out and out["query_gt_cost"].shape == (3, 16)
    assert torch.isfinite(out["query_gt_cost"]).all()
    print("  [PASS] query_gt_cost present & finite")

    # 反向：梯度能流到 query_dirs 和 kappa
    out["n_cam_wls"].sum().backward()
    assert solver.query_dirs.grad is not None and torch.isfinite(solver.query_dirs.grad).all()
    assert solver.kappa.grad is not None and torch.isfinite(solver.kappa.grad).all()
    print("  [PASS] gradients flow to query_dirs & kappa")

    # 数值稳定：kappa 很大时也不 NaN
    with torch.no_grad():
        solver.kappa.fill_(8.0)
    out2 = solver(p, pv, wl, R, rc, zi)
    assert torch.isfinite(out2["n_cam_wls"]).all()
    print("  [PASS] large kappa numerically stable")


def test_full_model_onnx():
    torch.manual_seed(2)
    model = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=False, use_inter_ctx=True,
        use_learned_query=True, k_queries=16,
    ).eval()
    wrapper = InstanceHeadV3MHONNXWrapper(model.inst_head).eval()
    with tempfile.TemporaryDirectory() as td:
        head_onnx = os.path.join(td, "p2_head.onnx")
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
        print(f"  [PASS] P2 ONNX Opset-17 export parity: max_abs_err={max_err:.2e}")


if __name__ == "__main__":
    test_solver_forward_unit()
    test_solver_gt_cost_and_grad()
    test_full_model_onnx()
    print("\nP2 LEARNED PLAN QUERY TESTS PASSED!")
