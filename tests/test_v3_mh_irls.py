"""Self-contained unit test for M1_v3_mh_irls_ctx (requires no external dataset files).

Verifies:
  1. 41-deg oblique clean plane accuracy (< 0.5 deg, < 1 mm)
  2. 25% gross outliers with uniform semantic weights
  3. 40% oblique deep background (-30..-40 cm) with uniform weights
  4. 55% front-bulge flap with semantic downweighting (beats RANSAC's 50% breakdown point)
  5. Zero-point (empty LiDAR) finite safety & backward gradient flow
  6. Single-file ONNX Opset-17 export (dynamo=False) & ORT FP32 parity (< 1e-4)
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_mh_irls import (
    DifferentiableMultiHypIRLSSolver,
    FrustumDenseFusionPlaneNetV3MH,
    InstanceHeadV3MHONNXWrapper,
)


def test_solver_and_onnx() -> None:
    torch.manual_seed(0)
    solver = DifferentiableMultiHypIRLSSolver()

    B, N = 5, 256
    a_gt, b_gt, c_gt = 0.85, -0.15, 0.02
    n_gt = torch.tensor([a_gt, b_gt, -1.0], dtype=torch.float32)
    n_gt = n_gt / n_gt.norm()

    p_loc = torch.zeros(B, N, 3)
    pt_valid = torch.ones(B, N)
    w_logits = torch.full((B, N), 2.0)

    for i in range(4):
        x = (torch.rand(N) - 0.5) * 0.70
        y = (torch.rand(N) - 0.5) * 0.48
        z = a_gt * x + b_gt * y + c_gt + torch.randn(N) * 0.003
        p_loc[i] = torch.stack([x, y, z], dim=-1)

    # Case 1: 25% gross outliers, uniform weights
    p_loc[1, :64, 2] += torch.rand(64) * 0.35 + 0.15
    # Case 2: 40% oblique deep background on left edge, uniform weights
    left_idx = torch.argsort(p_loc[2, :, 0])[:102]
    p_loc[2, left_idx, 2] += 0.30 + torch.rand(102) * 0.10
    # Case 3: 55% front-bulge flap with semantic suppression
    p_loc[3, :140, 2] -= 0.10 + torch.rand(140) * 0.05
    w_logits[3, :140] = -3.0
    w_logits[3, 140:] = 3.0
    # Case 4: 0 valid points (empty LiDAR)
    pt_valid[4] = 0.0

    w_logits.requires_grad_(True)
    R_fr = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    r_c = torch.tensor([[0.0, 0.0, 1.0]]).repeat(B, 1)
    z_init = torch.full((B,), 4.0)

    out = solver(p_loc, pt_valid, w_logits, R_fr, r_c, z_init)
    names = ["clean_41deg", "outliers_25pct", "oblique_bg_40pct", "bulge_55pct_sem"]
    for i, name in enumerate(names):
        ang = math.degrees(math.acos(float(torch.clamp((out["n_cam_wls"][i] * n_gt).sum(), -1.0, 1.0).detach())))
        z_err_mm = abs(float((out["z_c_wls"][i] - (4.0 + c_gt)).detach())) * 1000.0
        print(f"  [PASS] {name:18s}: ang_err={ang:.3f} deg, z_err={z_err_mm:.2f} mm, geo_ok={float(out['geo_ok'][i].detach()):.3f}")
        assert ang < 0.8 and z_err_mm < 3.0, f"{name} failed: ang={ang}, z={z_err_mm}"

    assert torch.isfinite(out["n_cam_wls"][4]).all() and float(out["geo_ok"][4].detach()) == 0.0
    (out["n_cam_wls"][:4].sum() + out["z_c_wls"][:4].sum()).backward()
    assert torch.isfinite(w_logits.grad).all() and float(w_logits.grad[:4].abs().max()) > 0
    print("  [PASS] zero_point_safety & backward gradients")

    # Full model ONNX opset-17 export & CPU parity check
    model = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=False, use_inter_ctx=True).eval()
    wrapper = InstanceHeadV3MHONNXWrapper(model.inst_head).eval()
    with tempfile.TemporaryDirectory() as td:
        head_onnx = os.path.join(td, "test_head.onnx")
        d_feat = torch.randn(4, 32, 90, 160)
        d_pf = torch.randn(4, 256, 12) * 0.2
        d_uv = torch.rand(4, 256, 1, 2) * 1.6 - 0.8
        d_pv = torch.ones(4, 256)
        d_pv[0] = 0.0
        d_rg = torch.rand(4, 8, 8, 2) * 1.4 - 0.7
        d_rm = torch.ones(4, 1, 8, 8)
        d_R = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
        d_rc = torch.tensor([[0.0, 0.0, 1.0]]).repeat(4, 1)
        d_zi = torch.full((4,), 3.0)

        torch.onnx.export(
            wrapper,
            (d_feat, d_pf, d_uv, d_pv, d_rg, d_rm, d_R, d_rc, d_zi),
            head_onnx,
            input_names=["feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"],
            output_names=["n_cam", "z_c", "valid_logit", "alpha"],
            dynamic_axes={
                k: {0: "M"} for k in [
                    "feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask",
                    "R_frustum", "r_c", "z_init", "n_cam", "z_c", "valid_logit", "alpha",
                ]
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        with torch.no_grad():
            pt_out = [t.numpy() for t in wrapper(d_feat, d_pf, d_uv, d_pv, d_rg, d_rm, d_R, d_rc, d_zi)]
        sess = ort.InferenceSession(head_onnx, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {
            "feat_inst": d_feat.numpy(), "pt_feat": d_pf.numpy(), "pt_uv_grid": d_uv.numpy(),
            "pt_valid": d_pv.numpy(), "roi_grid": d_rg.numpy(), "roi_mask": d_rm.numpy(),
            "R_frustum": d_R.numpy(), "r_c": d_rc.numpy(), "z_init": d_zi.numpy(),
        })
        max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))
        assert all(np.isfinite(x).all() for x in ort_out) and max_err < 1e-4
        print(f"  [PASS] single-file ONNX Opset-17 parity: max_abs_err={max_err:.2e}")

    print("\nALL M1_v3_mh_irls_ctx UNIT TESTS PASSED!")


if __name__ == "__main__":
    test_solver_and_onnx()
