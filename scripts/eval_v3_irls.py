"""Unified 4-suite evaluation of M1_v3_irls_ctx vs v2 models & RANSAC-3D."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.geometry import normal_orient_toward_cam
from src.models.plan2_v2_models import FrustumDenseFusionPlaneNetV2
from src.models.plan2_v3_irls import FrustumDenseFusionPlaneNetV3
from src.real_dataset import CuratedBaleDataset, collate_curated_batch

TENSOR_KEYS = [
    "images", "img_idx", "anchor_2d", "r_c", "R_frustum", "z_init",
    "pt_feat", "pt_uv_grid", "pt_valid", "pt_cam_sample", "aux_lbl",
    "roi_grid", "roi_mask", "n_cam_gt", "z_c_gt", "pc_cam_gt",
    "valid_gt", "supervise_reg", "supervise_valid", "supervise_aux",
]


def move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = dict(batch)
    for k in TENSOR_KEYS:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)
    return out


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fit_ransac_3d(pts_cam: np.ndarray, r_c: np.ndarray, z_init: float, rng: np.random.Generator) -> Tuple[np.ndarray, float, float]:
    if len(pts_cam) < 6:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64), float(z_init), 0.0
    z_p15 = float(np.percentile(pts_cam[:, 2], 15))
    fg = pts_cam[pts_cam[:, 2] <= (z_p15 + 0.80)]
    if len(fg) < 6:
        fg = pts_cam
    n_pts = len(fg)
    best_inliers = None
    best_cnt = -1
    iters = min(80, max(25, n_pts))
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = fg[idx[0]], fg[idx[1]], fg[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n = n / ln
        inl = np.abs((fg - p0) @ n) < 0.025
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl
    if best_inliers is None or best_cnt < 5:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64), float(z_init), 0.1
    sub = fg[best_inliers]
    mu = sub.mean(axis=0)
    cov = np.cov((sub - mu).T)
    _, eigvecs = np.linalg.eigh(cov)
    n = normal_orient_toward_cam(eigvecs[:, 0])
    denom = float(np.dot(n, r_c))
    if abs(denom) > 1e-4:
        z_c = float(np.dot(n, mu) / denom)
        if not (0.2 < z_c < 30.0):
            z_c = float(z_init)
    else:
        z_c = float(z_init)
    return n, z_c, float(best_cnt / max(n_pts, 1))


def compute_metrics(ang_errs, z_abs_mm, z_signed_mm, body_p50_mm, val_gts, val_probs, alphas, forward_calls):
    ang = np.asarray(ang_errs, dtype=np.float64)
    zabs = np.asarray(z_abs_mm, dtype=np.float64)
    zsig = np.asarray(z_signed_mm, dtype=np.float64)
    bp50 = np.asarray(body_p50_mm, dtype=np.float64)
    yt = np.asarray(val_gts, dtype=np.int64)
    yp = np.asarray(val_probs, dtype=np.float64)
    yhat = (yp >= 0.5).astype(np.int64)
    out = {
        "n_reg": int(len(ang)),
        "forward_calls": int(forward_calls),
        "ang_mean_deg": round(float(ang.mean()), 3) if len(ang) else None,
        "ang_p50_deg": round(float(np.percentile(ang, 50)), 3) if len(ang) else None,
        "ang_p90_deg": round(float(np.percentile(ang, 90)), 3) if len(ang) else None,
        "ang_p95_deg": round(float(np.percentile(ang, 95)), 3) if len(ang) else None,
        "ang_lt_3deg_pct": round(float((ang < 3.0).mean() * 100.0), 2) if len(ang) else None,
        "ang_lt_5deg_pct": round(float((ang < 5.0).mean() * 100.0), 2) if len(ang) else None,
        "z_mae_mm": round(float(zabs.mean()), 2) if len(zabs) else None,
        "z_p50_mm": round(float(np.percentile(zabs, 50)), 2) if len(zabs) else None,
        "z_p95_mm": round(float(np.percentile(zabs, 95)), 2) if len(zabs) else None,
        "z_bias_mm": round(float(zsig.mean()), 2) if len(zsig) else None,
        "z_lt_20mm_pct": round(float((zabs < 20.0).mean() * 100.0), 2) if len(zabs) else None,
        "body_p50_mm": round(float(bp50.mean()), 2) if len(bp50) else None,
        "mean_alpha": round(float(np.mean(alphas)), 3) if len(alphas) else None,
    }
    if len(yt):
        out["valid_f1"] = round(float(f1_score(yt, yhat, zero_division=0)), 4)
        out["valid_auroc"] = round(float(roc_auc_score(yt, yp)), 4) if len(np.unique(yt)) == 2 else None
        out["passA_pct"] = round(float(yhat[yt == 1].mean() * 100.0), 2) if np.any(yt == 1) else None
        out["fpB_pct"] = round(float(yhat[yt == 0].mean() * 100.0), 2) if np.any(yt == 0) else None
    return out


@torch.no_grad()
def eval_model(model, kind, loader, device):
    if model is not None:
        model.eval()
    rng = np.random.default_rng(12345)
    ang_errs, z_abs_mm, z_signed_mm, body_p50_mm = [], [], [], []
    val_gts, val_probs, alphas = [], [], []
    forward_calls = 0

    for batch in loader:
        if batch.get("empty", False):
            continue
        sup_reg = batch["supervise_reg"].numpy() > 0.5
        sup_val = batch["supervise_valid"].numpy() > 0.5
        valid_gt = batch["valid_gt"].numpy()
        n_gt = batch["n_cam_gt"].numpy()
        z_gt = batch["z_c_gt"].numpy()
        r_c = batch["r_c"].numpy()
        z_init = batch["z_init"].numpy()
        pt_cam = batch["pt_cam_sample"].numpy()
        pt_val = batch["pt_valid"].numpy() > 0.5
        aux_lbl = batch["aux_lbl"].numpy()

        if kind == "ransac":
            n_pred = np.zeros_like(n_gt); z_pred = np.zeros_like(z_gt); probs = np.zeros_like(valid_gt)
            raw_list = batch["raw_pts_cam_list"]
            for i in range(len(raw_list)):
                ni, zi, ci = fit_ransac_3d(raw_list[i], r_c[i], float(z_init[i]), rng)
                n_pred[i] = ni; z_pred[i] = zi; probs[i] = ci; forward_calls += 1
            alp = np.full(len(n_gt), np.nan)
        else:
            batch_dev = move_batch(batch, device)
            preds = model(batch_dev, return_aux=False)
            forward_calls += 1
            if kind == "v3_irls_only":
                n_pred = preds["n_cam_wls"].cpu().numpy()
                z_pred = preds["z_c_wls"].cpu().numpy()
            else:
                n_pred = preds["n_cam"].cpu().numpy()
                z_pred = preds["z_c"].cpu().numpy()
            probs = torch.sigmoid(preds["valid_logit"]).cpu().numpy()
            alp = preds["alpha"].cpu().numpy()

        reg_mask = sup_reg & (valid_gt > 0.5)
        for i in np.nonzero(reg_mask)[0]:
            cos_a = float(np.clip(np.dot(n_pred[i], n_gt[i]), -1.0, 1.0))
            ang_errs.append(float(np.degrees(np.arccos(cos_a))))
            dz = float((z_pred[i] - z_gt[i]) * 1000.0)
            z_abs_mm.append(abs(dz))
            z_signed_mm.append(dz)
            if np.isfinite(alp[i]):
                alphas.append(float(alp[i]))
            bm = pt_val[i] & (aux_lbl[i] == 2)
            if np.any(bm):
                pc_hat = z_pred[i] * r_c[i]
                res_mm = np.abs((pt_cam[i][bm] - pc_hat[None, :]) @ n_pred[i]) * 1000.0
                body_p50_mm.append(float(np.median(res_mm)))
        if np.any(sup_val):
            val_probs.extend(probs[sup_val].tolist())
            val_gts.extend((valid_gt[sup_val] > 0.5).astype(np.int64).tolist())

    return compute_metrics(ang_errs, z_abs_mm, z_signed_mm, body_p50_mm, val_gts, val_probs, alphas, forward_calls)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(PROJECT_ROOT, "results_v3_irls")
    os.makedirs(out_dir, exist_ok=True)

    v3_ckpt_path = os.path.join(PROJECT_ROOT, "checkpoints_v3_irls/M1_v3_irls_ctx_best.pt")
    v3_ckpt = torch.load(v3_ckpt_path, map_location="cpu", weights_only=False)
    m_v3 = FrustumDenseFusionPlaneNetV3(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
    m_v3.load_state_dict(v3_ckpt["state_dict"], strict=True)

    v2_rec_path = os.path.join(PROJECT_ROOT, "checkpoints_vendor500_pure_real/M1_v2_wls_vendor500_recentered_best.pt")
    m_v2_rec = FrustumDenseFusionPlaneNetV2(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=False).to(device)
    m_v2_rec.load_state_dict(torch.load(v2_rec_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    v2_prev_path = os.path.join(PROJECT_ROOT, "checkpoints_v2/M1_v2_wls_best.pt")
    m_v2_prev = FrustumDenseFusionPlaneNetV2(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=False).to(device)
    m_v2_prev.load_state_dict(torch.load(v2_prev_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    models = [
        ("M1_v3_irls_ctx", "v3", m_v3, {"ckpt": os.path.abspath(v3_ckpt_path), "sha256": file_sha256(v3_ckpt_path), "epoch": v3_ckpt.get("epoch")}),
        ("M1_v3_irls_ctx (IRLS-only)", "v3_irls_only", m_v3, {"ckpt": os.path.abspath(v3_ckpt_path)}),
        ("M1_v2_wls_vendor500_rec", "v2", m_v2_rec, {"ckpt": os.path.abspath(v2_rec_path)}),
        ("M1_v2_wls_prev_90f_synth", "v2", m_v2_prev, {"ckpt": os.path.abspath(v2_prev_path)}),
        ("RANSAC-3D", "ransac", None, {"ckpt": None}),
    ]

    suites = [
        ("vendor500_test_recentered", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), "test"),
        ("curated_test_daylight", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_daylight"),
        ("curated_test_dark99", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_dark99"),
        ("bale_v13_synth_test", os.path.join(PROJECT_ROOT, "data/bale_v13_synth"), "test"),
    ]

    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {n: meta for n, _, _, meta in models}, "suites": {}}
    for sname, sdir, ssplit in suites:
        ds = CuratedBaleDataset(sdir, split=ssplit, augment=False, is_real=(sname != "bale_v13_synth_test"), enable_geo_aug=False, seed=42)
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=True)
        print(f"\n================ SUITE: {sname} (frames={len(ds)}) ================", flush=True)
        report["suites"][sname] = {}
        for mname, kind, m, _ in models:
            res = eval_model(m, kind, loader, device)
            report["suites"][sname][mname] = res
            print(
                f"  {mname:28s} | n={res['ang_mean_deg']:5.2f} (p50={res['ang_p50_deg']:4.2f}, p95={res['ang_p95_deg']:5.2f}, <3d={res['ang_lt_3deg_pct']:4.1f}%, <5d={res['ang_lt_5deg_pct']:5.1f}%) | "
                f"z={res['z_mae_mm']:5.1f}mm (p50={res['z_p50_mm']:4.1f}, bias={res['z_bias_mm']:+5.1f}, <20mm={res['z_lt_20mm_pct']:5.1f}%) | "
                f"bp50={res['body_p50_mm']:4.1f}mm | alp={str(res['mean_alpha']):>5s} | "
                f"auc={str(res.get('valid_auroc')):>6s} f1={str(res.get('valid_f1')):>6s} fpB={str(res.get('fpB_pct')):>5s}%",
                flush=True,
            )

    out_path = os.path.join(out_dir, "eval_v3_irls.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
