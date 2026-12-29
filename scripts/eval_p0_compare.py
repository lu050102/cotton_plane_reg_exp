"""Evaluate P0 (use_cross_attn=True) against the M1 baseline on the 101-frame test set.

Reports the same metrics as scripts/eval_v3_mh_irls.py plus pt-weight AUROC / point-to-plane
error metrics to check whether the cross-attention improved per-point semantic weighting.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_mh_irls import FrustumDenseFusionPlaneNetV3MH
from src.real_dataset import CuratedBaleDataset, collate_curated_batch
from scripts.eval_v3_irls import file_sha256, move_batch
from scripts.eval_v3_irls import compute_metrics


def load_model(ckpt_path: str, use_cross_attn: bool, device):
    m = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=True,
        use_inter_ctx=True, use_cross_attn=use_cross_attn,
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


@torch.no_grad()
def eval_full(model, loader, device):
    """V3 metrics + pt-weight AUROC (body vs non-body) + body point residual."""
    ang, zabs, zsig, bp50 = [], [], [], []
    val_gts, val_probs, alphas = [], [], []
    w_scores, w_labels = [], []
    for batch in loader:
        if batch.get("empty", False):
            continue
        sup_reg = batch["supervise_reg"].numpy() > 0.5
        sup_val = batch["supervise_valid"].numpy() > 0.5
        valid_gt = batch["valid_gt"].numpy()
        n_gt = batch["n_cam_gt"].numpy()
        z_gt = batch["z_c_gt"].numpy()
        r_c = batch["r_c"].numpy()
        pt_cam = batch["pt_cam_sample"].numpy()
        pt_val = batch["pt_valid"].numpy() > 0.5
        aux_lbl = batch["aux_lbl"].numpy()

        # point-wise semantic weight AUROC: aux_lbl==2 (body) vs aux_lbl==0/-1 (flap/bg)
        w_raw = batch["pt_w_raw"].numpy() if "pt_w_raw" in batch else None
        bd = move_batch(batch, device)
        preds = model(bd, return_aux=False)
        n_pred = preds["n_cam"].cpu().numpy()
        z_pred = preds["z_c"].cpu().numpy()
        probs = torch.sigmoid(preds["valid_logit"]).cpu().numpy()
        alp = preds["alpha"].cpu().numpy()
        w_sem = preds["pt_w_raw"].cpu().numpy()
        for i in range(len(w_sem)):
            pv = pt_val[i]
            if pv.sum() < 1:
                continue
            lab = aux_lbl[i].copy()
            keep = pv & ((lab == 2) | (lab == 0) | (lab == -1))
            if keep.sum() < 2:
                continue
            y = (lab[keep] == 2).astype(np.int64)
            if len(np.unique(y)) == 2:
                w_scores.append(w_sem[i][keep])
                w_labels.append(y)

        reg_mask = sup_reg & (valid_gt > 0.5)
        for i in np.nonzero(reg_mask)[0]:
            cos_a = float(np.clip(np.dot(n_pred[i], n_gt[i]), -1.0, 1.0))
            ang.append(float(np.degrees(np.arccos(cos_a))))
            dz = float((z_pred[i] - z_gt[i]) * 1000.0)
            zabs.append(abs(dz)); zsig.append(dz); alphas.append(float(alp[i]))
            bm = pt_val[i] & (aux_lbl[i] == 2)
            if np.any(bm):
                pc_hat = z_pred[i] * r_c[i]
                bp50.append(float(np.median(np.abs((pt_cam[i][bm] - pc_hat[None, :]) @ n_pred[i]) * 1000.0)))
        if np.any(sup_val):
            val_probs.extend(probs[sup_val].tolist())
            val_gts.extend((valid_gt[sup_val] > 0.5).astype(np.int64).tolist())

    out = compute_metrics(ang, zabs, zsig, bp50, val_gts, val_probs, alphas, 1)
    if w_scores:
        ws = np.concatenate(w_scores); wl = np.concatenate(w_labels)
        out["pt_weight_auroc"] = round(float(roc_auc_score(wl, ws)), 4)
        out["body_w_mean"] = round(float(ws[wl == 1].mean()), 4)
        out["nonbody_w_mean"] = round(float(ws[wl == 0].mean()), 4)
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls")
    base_ckpt = os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_best.pt")
    p0_ckpt = os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_p0_best.pt")

    ds = CuratedBaleDataset(os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"),
                            split="test", augment=False, is_real=True, enable_geo_aug=False, seed=42)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=True)

    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "suites": {}}
    for name, ckpt, cross in [("M1_base", base_ckpt, False), ("P0_cross_attn", p0_ckpt, True)]:
        if not os.path.isfile(ckpt):
            print(f"[skip] {name}: missing {ckpt}")
            continue
        model = load_model(ckpt, cross, device)
        t0 = time.time()
        res = eval_full(model, loader, device)
        res["ckpt_sha256"] = file_sha256(ckpt)
        report["suites"][name] = res
        print(f"{name:14s} | n={res['ang_mean_deg']:.2f} (p50={res['ang_p50_deg']:.2f}, p95={res['ang_p95_deg']:.2f}, <3d={res['ang_lt_3deg_pct']:.1f}%)"
              f" | z={res['z_mae_mm']:.1f}mm (p50={res['z_p50_mm']:.1f}, p95={res['z_p95_mm']:.1f})"
              f" | alp={res['mean_alpha']:.3f} | f1={res.get('valid_f1')} auroc={res.get('valid_auroc')}"
              f" | pt_w_auroc={res.get('pt_weight_auroc')} body_w={res.get('body_w_mean')} nonbody_w={res.get('nonbody_w_mean')}"
              f" | {time.time()-t0:.1f}s", flush=True)

    out_path = os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "eval_p0_compare.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
