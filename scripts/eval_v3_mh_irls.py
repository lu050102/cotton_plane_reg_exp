"""4-suite evaluation comparing M1_v3_mh_irls_ctx (val-best Ep00 & Ep16) vs M1_v3_irls_ctx & RANSAC-3D."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.eval_v3_irls import eval_model, file_sha256
from src.models.plan2_v3_irls import FrustumDenseFusionPlaneNetV3
from src.models.plan2_v3_mh_irls import FrustumDenseFusionPlaneNetV3MH, load_v3mh_warmstart
from src.real_dataset import CuratedBaleDataset, collate_curated_batch


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(PROJECT_ROOT, "results_v3_mh_irls")
    os.makedirs(out_dir, exist_ok=True)

    # Val-best Ep00: M1_v3_irls_ctx_best.pt loaded into 33-hypothesis consensus solver (val sc=6.81)
    ckpt_ep00 = os.path.join(PROJECT_ROOT, "checkpoints_v3_irls/M1_v3_irls_ctx_best.pt")
    m_mh_ep00 = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
    load_v3mh_warmstart(m_mh_ep00, ckpt_ep00)

    # Fine-tuned Ep16 (val sc=7.14)
    ckpt_ep16 = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt")
    m_mh_ep16 = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
    m_mh_ep16.load_state_dict(torch.load(ckpt_ep16, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    # Previous single-init V3 for direct delta comparison
    m_v3_old = FrustumDenseFusionPlaneNetV3(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
    m_v3_old.load_state_dict(torch.load(ckpt_ep00, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    models = [
        ("M1_v3_mh_ep00 (val-best)", "v3", m_mh_ep00, {"ckpt": os.path.abspath(ckpt_ep00), "sha256": file_sha256(ckpt_ep00)}),
        ("M1_v3_mh_ep00 (IRLS-only)", "v3_irls_only", m_mh_ep00, {"ckpt": os.path.abspath(ckpt_ep00)}),
        ("M1_v3_mh_ep16 (ft)", "v3", m_mh_ep16, {"ckpt": os.path.abspath(ckpt_ep16), "sha256": file_sha256(ckpt_ep16)}),
        ("M1_v3_mh_ep16 (IRLS-only)", "v3_irls_only", m_mh_ep16, {"ckpt": os.path.abspath(ckpt_ep16)}),
        ("M1_v3_irls_old (1-init)", "v3", m_v3_old, {"ckpt": os.path.abspath(ckpt_ep00)}),
        ("RANSAC-3D", "ransac", None, {"ckpt": None}),
    ]

    suites = [
        ("vendor500_test_recentered", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), "test"),
        ("curated_test_daylight", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_daylight"),
        ("curated_test_dark99", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_dark99"),
        ("bale_v13_synth_test", os.path.join(PROJECT_ROOT, "data/bale_v13_synth"), "test"),
    ]

    report: Dict[str, Any] = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {n: meta for n, _, _, meta in models}, "suites": {}}
    for sname, sdir, ssplit in suites:
        ds = CuratedBaleDataset(sdir, split=ssplit, augment=False, is_real=(sname != "bale_v13_synth_test"), enable_geo_aug=False, seed=42)
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=True)
        print(f"\n================ SUITE: {sname} (frames={len(ds)}) ================", flush=True)
        report["suites"][sname] = {}
        for mname, kind, m, _ in models:
            res = eval_model(m, kind, loader, device)
            report["suites"][sname][mname] = res
            print(
                f"  {mname:27s} | n={res['ang_mean_deg']:5.2f} (p50={res['ang_p50_deg']:4.2f}, p95={res['ang_p95_deg']:5.2f}, <3d={res['ang_lt_3deg_pct']:4.1f}%, <5d={res['ang_lt_5deg_pct']:5.1f}%) | "
                f"z={res['z_mae_mm']:5.1f}mm (p50={res['z_p50_mm']:4.1f}, <20mm={res['z_lt_20mm_pct']:5.1f}%) | "
                f"bp50={res['body_p50_mm']:4.1f}mm | alp={str(res['mean_alpha']):>5s} | auc={str(res.get('valid_auroc')):>6s} fpB={str(res.get('fpB_pct')):>5s}%",
                flush=True,
            )

    # Also print frame_000408 specifically!
    ds_v = CuratedBaleDataset(os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), split="test", augment=False, is_real=True, enable_geo_aug=False, seed=42)
    f_idx = ds_v.stems.index("frame_000408")
    ds_408 = CuratedBaleDataset(os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), stems=["frame_000408"], augment=False, is_real=True, enable_geo_aug=False, seed=42)
    l_408 = DataLoader(ds_408, batch_size=1, shuffle=False, collate_fn=collate_curated_batch)
    print("\n================ SPOT CHECK: frame_000408 (40 bales) ================", flush=True)
    report["frame_000408"] = {}
    for mname, kind, m, _ in models:
        r408 = eval_model(m, kind, l_408, device)
        report["frame_000408"][mname] = r408
        print(f"  {mname:27s} | n={r408['ang_mean_deg']:5.2f} (p50={r408['ang_p50_deg']:4.2f}, p95={r408['ang_p95_deg']:5.2f}, <5d={r408['ang_lt_5deg_pct']:5.1f}%) | z={r408['z_mae_mm']:5.1f}mm | bp50={r408['body_p50_mm']:4.1f}mm", flush=True)

    out_path = os.path.join(out_dir, "eval_v3_mh_irls.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_path}")
main()
