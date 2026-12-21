"""Evaluate M1_v3_mh_irls_ctx vs RANSAC-3D (and optional prior checkpoints) across all available test suites."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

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

    ckpt_mh = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt")
    if not os.path.isfile(ckpt_mh):
        raise FileNotFoundError(
            f"找不到模型权重: {ckpt_mh}\n请先运行: python scripts/train_v3_mh_irls.py --epochs 35"
        )

    m_mh = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
    m_mh.load_state_dict(torch.load(ckpt_mh, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    models = [
        ("M1_v3_mh_irls_ctx", "v3", m_mh, {"ckpt": os.path.abspath(ckpt_mh), "sha256": file_sha256(ckpt_mh)}),
        ("M1_v3_mh_irls_ctx (IRLS-only)", "v3_irls_only", m_mh, {"ckpt": os.path.abspath(ckpt_mh)}),
    ]

    ckpt_old = os.path.join(PROJECT_ROOT, "checkpoints_v3_irls/M1_v3_irls_ctx_best.pt")
    if os.path.isfile(ckpt_old):
        m_old = FrustumDenseFusionPlaneNetV3(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
        m_old.load_state_dict(torch.load(ckpt_old, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        models.append(("M1_v3_irls_old (1-init)", "v3", m_old, {"ckpt": os.path.abspath(ckpt_old)}))

    models.append(("RANSAC-3D", "ransac", None, {"ckpt": None}))

    candidate_suites = [
        ("vendor500_test_recentered", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), "test"),
        ("curated_test_daylight", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_daylight"),
        ("curated_test_dark99", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_dark99"),
        ("bale_v13_synth_test", os.path.join(PROJECT_ROOT, "data/bale_v13_synth"), "test"),
    ]
    suites = [(n, d, sp) for n, d, sp in candidate_suites if os.path.isfile(os.path.join(d, "splits.json"))]
    if not suites:
        raise FileNotFoundError("data/ 下未找到任何已准备好的测试集，请先运行 scripts/prepare_from_vendor_zip.py")

    report: Dict[str, Any] = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {n: meta for n, _, _, meta in models}, "suites": {}}
    for sname, sdir, ssplit in suites:
        ds = CuratedBaleDataset(sdir, split=ssplit, augment=False, is_real=(sname != "bale_v13_synth_test"), enable_geo_aug=False, seed=42)
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=(device.type == "cuda"))
        print(f"\n================ SUITE: {sname} (frames={len(ds)}) ================", flush=True)
        report["suites"][sname] = {}
        for mname, kind, m, _ in models:
            res = eval_model(m, kind, loader, device)
            report["suites"][sname][mname] = res
            print(
                f"  {mname:30s} | n={res['ang_mean_deg']:5.2f} (p50={res['ang_p50_deg']:4.2f}, p95={res['ang_p95_deg']:5.2f}, <3d={res['ang_lt_3deg_pct']:4.1f}%, <5d={res['ang_lt_5deg_pct']:5.1f}%) | "
                f"z={res['z_mae_mm']:5.1f}mm (p50={res['z_p50_mm']:4.1f}, <20mm={res['z_lt_20mm_pct']:5.1f}%) | "
                f"bp50={res['body_p50_mm']:4.1f}mm | alp={str(res['mean_alpha']):>5s}",
                flush=True,
            )

    out_path = os.path.join(out_dir, "eval_v3_mh_irls.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
