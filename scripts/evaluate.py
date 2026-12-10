#!/usr/bin/env python3
"""Stratified evaluation on held-out test set across all baselines and Plan-2 models."""

import argparse
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.dataset import BaleFrameDataset, collate_frame_batch
from src.models.ransac_baselines import ransac_3d_plane, ransac_vertical_plane
from scripts.train import build_model, move_batch_to_device


CONDS = ["normal", "protruding_bag", "torn_flat", "tilted", "sparse_occluded", "invalid_deformed"]


def summarize_records(records: List[Dict]) -> Dict:
    """Compute overall and per-condition metrics from per-instance prediction records."""
    def agg(recs: List[Dict]) -> Dict:
        valid_recs = [r for r in recs if r["valid_gt"] > 0.5]
        out: Dict = {"n_total": len(recs), "n_valid": len(valid_recs)}
        if valid_recs:
            angs = np.array([r["ang_deg"] for r in valid_recs], dtype=np.float64)
            zerrs = np.array([r["depth_mm"] for r in valid_recs], dtype=np.float64)
            chk = np.array([r["body_chk_mm"] for r in valid_recs if r["body_chk_mm"] is not None], dtype=np.float64)
            out.update({
                "normal_mean_deg": round(float(np.mean(angs)), 2),
                "normal_p50_deg": round(float(np.percentile(angs, 50)), 2),
                "normal_p95_deg": round(float(np.percentile(angs, 95)), 2),
                "depth_mae_mm": round(float(np.mean(zerrs)), 2),
                "depth_p50_mm": round(float(np.percentile(zerrs, 50)), 2),
                "depth_p95_mm": round(float(np.percentile(zerrs, 95)), 2),
                "body_chk_mae_mm": round(float(np.mean(chk)), 2) if len(chk) else None,
            })
        vg = np.array([r["valid_gt"] for r in recs], dtype=np.int32)
        vp = np.array([r["valid_prob"] for r in recs], dtype=np.float64)
        if len(np.unique(vg)) > 1:
            out["valid_auroc"] = round(float(roc_auc_score(vg, vp)), 4)
            out["valid_f1"] = round(float(f1_score(vg, (vp >= 0.5).astype(np.int32), zero_division=0)), 4)
        return out

    res = {"overall": agg(records), "by_condition": {}}
    for c in CONDS:
        sub = [r for r in records if r["condition"] == c]
        if sub:
            res["by_condition"][c] = agg(sub)
    return res


def eval_ransac(test_ds: BaleFrameDataset, method: str) -> List[Dict]:
    fn = ransac_vertical_plane if method == "RANSAC-Vertical" else ransac_3d_plane
    records = []
    for i in range(len(test_ds)):
        item = test_ds[i]
        for idx, inst in enumerate(item["instances"]):
            pts = inst["raw_pts_cam"].astype(np.float64)
            rc = inst["r_c"].astype(np.float64)
            n_p, z_p, pc_p, v_prob = fn(pts, rc, seed=42 + i * 20 + idx)

            n_g = inst["n_cam_gt"].astype(np.float64)
            z_g = float(inst["z_c_gt"])
            ang = float(np.degrees(np.arccos(np.clip(np.dot(n_p, n_g), -1.0, 1.0))))
            d_mm = abs(z_p - z_g) * 1000.0

            pt_cam_s = inst["pt_cam_sample"].astype(np.float64)
            body_m = (inst["aux_lbl"] == 2) & (inst["pt_valid"] > 0.5)
            chk_mm = float(np.mean(np.abs((pt_cam_s[body_m] - pc_p[None, :]) @ n_p)) * 1000.0) if np.any(body_m) else None

            records.append({
                "condition": inst["condition"],
                "valid_gt": float(inst["valid_gt"]),
                "valid_prob": float(v_prob),
                "ang_deg": ang,
                "depth_mm": d_mm,
                "body_chk_mm": chk_mm,
            })
    return records


@torch.no_grad()
def eval_neural(name: str, test_loader: DataLoader, device: torch.device) -> List[Dict]:
    ckpt_path = os.path.join(ROOT, "checkpoints", f"{name}_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    records = []
    for raw_batch in test_loader:
        if raw_batch.get("empty", False):
            continue
        batch = move_batch_to_device(raw_batch, device)
        preds = model(batch)
        n_p = preds["n_cam"].cpu().numpy()
        z_p = preds["z_c"].cpu().numpy()
        pc_p = preds["p_c"].cpu().numpy()
        vp = torch.sigmoid(preds["valid_logit"]).cpu().numpy()

        n_g = raw_batch["n_cam_gt"].numpy()
        z_g = raw_batch["z_c_gt"].numpy()
        vg = raw_batch["valid_gt"].numpy()
        pt_cam_s = raw_batch["pt_cam_sample"].numpy()
        aux_lbl = raw_batch["aux_lbl"].numpy()
        pt_val = raw_batch["pt_valid"].numpy()

        for b in range(len(n_p)):
            ang = float(np.degrees(np.arccos(np.clip(np.dot(n_p[b], n_g[b]), -1.0, 1.0))))
            d_mm = abs(float(z_p[b]) - float(z_g[b])) * 1000.0
            body_m = (aux_lbl[b] == 2) & (pt_val[b] > 0.5)
            chk_mm = float(np.mean(np.abs((pt_cam_s[b][body_m] - pc_p[b][None, :]) @ n_p[b])) * 1000.0) if np.any(body_m) else None

            records.append({
                "condition": raw_batch["conditions"][b],
                "valid_gt": float(vg[b]),
                "valid_prob": float(vp[b]),
                "ang_deg": ang,
                "depth_mm": d_mm,
                "body_chk_mm": chk_mm,
            })
    return records


def plot_results(summary: Dict, models: List[str]) -> None:
    plot_dir = os.path.join(ROOT, "results/plots")
    os.makedirs(plot_dir, exist_ok=True)

    # 1. Training curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for m_name in ["M3", "M2", "M1_no_aux", "M1"]:
        hpath = os.path.join(ROOT, "checkpoints", f"{m_name}_history.json")
        if not os.path.isfile(hpath):
            continue
        with open(hpath) as f:
            hist = json.load(f)
        eps = [r["epoch"] for r in hist]
        axes[0].plot(eps, [r["val_loss"] for r in hist], label=m_name, lw=2)
        axes[1].plot(eps, [r["val_normal_deg"] for r in hist], label=m_name, lw=2)
        axes[2].plot(eps, [r["val_depth_mm"] for r in hist], label=m_name, lw=2)
    axes[0].set_title("Validation Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].set_title("Validation Normal Error (deg)")
    axes[1].set_xlabel("Epoch")
    axes[2].set_title("Validation Anchor Depth MAE (mm)")
    axes[2].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "training_curves.png"), dpi=150)
    plt.close(fig)

    # 2. Stratified bar chart across 5 valid conditions
    valid_conds = ["normal", "protruding_bag", "torn_flat", "tilted", "sparse_occluded"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8))
    x = np.arange(len(valid_conds))
    w = 0.82 / len(models)
    for idx, m in enumerate(models):
        ang_vals = [summary[m]["by_condition"][c]["normal_mean_deg"] for c in valid_conds]
        z_vals = [summary[m]["by_condition"][c]["depth_mae_mm"] for c in valid_conds]
        offset = (idx - 0.5 * (len(models) - 1)) * w
        ax1.bar(x + offset, ang_vals, width=w, label=m)
        ax2.bar(x + offset, z_vals, width=w, label=m)
    ax1.set_xticks(x)
    ax1.set_xticklabels(valid_conds)
    ax1.set_ylabel("Normal Mean Error (deg)")
    ax1.set_title("Stratified Normal Angular Error on Held-Out Test Set (Lower is Better)")
    ax1.legend(ncol=3)
    ax1.grid(axis="y", alpha=0.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(valid_conds)
    ax2.set_ylabel("Anchor Depth MAE (mm)")
    ax2.set_title("Stratified Anchor Depth Error on Held-Out Test Set (Lower is Better)")
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "stratified_comparison.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data/bale_v13_synth"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = BaleFrameDataset(args.data_dir, split="test", augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_frame_batch)

    methods = ["RANSAC-Vertical", "RANSAC-3D", "M3", "M2", "M1_no_aux", "M1"]
    summary = {}
    for m in methods:
        if m.startswith("RANSAC"):
            recs = eval_ransac(test_ds, m)
        else:
            recs = eval_neural(m, test_loader, device)
        summary[m] = summarize_records(recs)

    out_json = os.path.join(ROOT, "results/benchmark_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== OVERALL TEST BENCHMARK ===")
    print("| Method | Normal Mean / P50 / P95 (deg) | Depth MAE / P50 / P95 (mm) | Body Check (mm) | valid AUROC / F1 |")
    print("|---|---|---|---|---|")
    for m in methods:
        o = summary[m]["overall"]
        print(
            f"| {m} | {o['normal_mean_deg']} / {o['normal_p50_deg']} / {o['normal_p95_deg']} | "
            f"{o['depth_mae_mm']} / {o['depth_p50_mm']} / {o['depth_p95_mm']} | "
            f"{o['body_chk_mae_mm']} | {o.get('valid_auroc','-')} / {o.get('valid_f1','-')} |"
        )

    print("\n=== PER-CONDITION NORMAL MEAN (deg) / DEPTH MAE (mm) ===")
    valid_conds = ["normal", "protruding_bag", "torn_flat", "tilted", "sparse_occluded"]
    print("| Method | " + " | ".join(valid_conds) + " |")
    print("|---" * (len(valid_conds) + 1) + "|")
    for m in methods:
        cells = []
        for c in valid_conds:
            sc = summary[m]["by_condition"][c]
            cells.append(f"{sc['normal_mean_deg']}° / {sc['depth_mae_mm']}mm")
        print(f"| {m} | " + " | ".join(cells) + " |")

    plot_results(summary, methods)
    print(f"\nSaved benchmark summary to {out_json} and plots to results/plots/")


if __name__ == "__main__":
    main()
