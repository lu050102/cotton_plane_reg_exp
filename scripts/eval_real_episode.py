#!/usr/bin/env python3
"""Zero-shot validation and visual overlay generation on the real 99-frame clamp_agv_old_01 delivery episode."""

import json
import os
import sys
from typing import Dict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.dataset import BaleFrameDataset, collate_frame_batch
from src.geometry import gram_schmidt_plane_basis
from src.models.ransac_baselines import ransac_3d_plane
from scripts.train import build_model, move_batch_to_device


REAL_EPISODE_DIR = os.path.expanduser(
    "~/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003"
)


def compute_plane_diagnostics(pts_cam: np.ndarray, n: np.ndarray, pc: np.ndarray) -> Dict:
    if len(pts_cam) == 0:
        return {"median_res_mm": None, "inlier_3cm": 0.0, "inlier_5cm": 0.0}
    res = np.abs((pts_cam - pc[None, :]) @ n)
    return {
        "median_res_mm": float(np.median(res) * 1000.0),
        "inlier_3cm": float(np.mean(res < 0.03)),
        "inlier_5cm": float(np.mean(res < 0.05)),
    }


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = BaleFrameDataset(REAL_EPISODE_DIR, augment=False)
    ckpt = torch.load(os.path.join(ROOT, "checkpoints/M1_best.pt"), map_location=device, weights_only=False)
    model = build_model("M1", pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    vis_dir = os.path.join(ROOT, "results/real_vis")
    os.makedirs(vis_dir, exist_ok=True)

    m1_med_res, m1_in3, m1_in5 = [], [], []
    r3_med_res, r3_in3, r3_in5 = [], [], []
    clean_ang_diffs = []
    valid_preds = []
    obj4_report = None
    vis_indices = {0, 15, 35, 55, 75, 95}

    for f_idx in range(len(ds)):
        raw_item = ds[f_idx]
        if len(raw_item["instances"]) == 0:
            continue
        raw_batch = collate_frame_batch([raw_item])
        batch = move_batch_to_device(raw_batch, device)
        preds = model(batch)

        n_m1 = preds["n_cam"].cpu().numpy()
        z_m1 = preds["z_c"].cpu().numpy()
        pc_m1 = preds["p_c"].cpu().numpy()
        vp_m1 = torch.sigmoid(preds["valid_logit"]).cpu().numpy()

        frame_records = []
        for b in range(len(n_m1)):
            pts = raw_batch["raw_pts_cam_list"][b].astype(np.float64)
            rc = raw_batch["r_c"][b].numpy().astype(np.float64)
            oid = raw_batch["obj_ids"][b]

            d_m1 = compute_plane_diagnostics(pts, n_m1[b].astype(np.float64), pc_m1[b].astype(np.float64))
            n_r3, z_r3, pc_r3, _ = ransac_3d_plane(pts, rc, seed=100 + f_idx * 20 + b)
            d_r3 = compute_plane_diagnostics(pts, n_r3, pc_r3)

            # Verify Gram-Schmidt orthonormal basis construction for every predicted normal
            ev1, ev2 = gram_schmidt_plane_basis(n_m1[b])
            assert abs(np.dot(ev1, n_m1[b])) < 1e-5 and abs(np.dot(ev1, ev2)) < 1e-5

            if d_m1["median_res_mm"] is not None:
                m1_med_res.append(d_m1["median_res_mm"])
                m1_in3.append(d_m1["inlier_3cm"])
                m1_in5.append(d_m1["inlier_5cm"])
                r3_med_res.append(d_r3["median_res_mm"])
                r3_in3.append(d_r3["inlier_3cm"])
                r3_in5.append(d_r3["inlier_5cm"])

            ang_r3_m1 = float(np.degrees(np.arccos(np.clip(np.dot(n_m1[b], n_r3), -1.0, 1.0))))
            if d_r3["inlier_3cm"] >= 0.80 and len(pts) >= 50:
                clean_ang_diffs.append(ang_r3_m1)
            valid_preds.append(float(vp_m1[b]))

            rec = {
                "obj_id": oid,
                "n_pts": len(pts),
                "m1_z_m": round(float(z_m1[b]), 3),
                "r3_z_m": round(float(z_r3), 3),
                "m1_med_res_mm": round(d_m1["median_res_mm"], 1) if d_m1["median_res_mm"] is not None else None,
                "m1_in3": round(d_m1["inlier_3cm"], 3),
                "r3_in3": round(d_r3["inlier_3cm"], 3),
                "ang_diff_deg": round(ang_r3_m1, 2),
                "valid_prob": round(float(vp_m1[b]), 3),
            }
            frame_records.append(rec)
            if raw_item["stem"] == "frame_000001" and oid == 4:
                obj4_report = rec

        if f_idx in vis_indices:
            img_path = os.path.join(REAL_EPISODE_DIR, "images", f"{raw_item['stem']}.png")
            img_vis = cv2.resize(cv2.imread(img_path), (640, 360))[:, :, ::-1].copy()
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
            ax1.imshow(img_vis)
            for b, rec in enumerate(frame_records):
                u, v = raw_batch["anchor_2d"][b].numpy()
                pc_tip = pc_m1[b] + 0.35 * n_m1[b]
                u_tip = ds.K[0, 0] * (pc_tip[0] / max(0.1, pc_tip[2])) + ds.K[0, 2]
                v_tip = ds.K[1, 1] * (pc_tip[1] / max(0.1, pc_tip[2])) + ds.K[1, 2]
                col = "lime" if rec["valid_prob"] >= 0.5 else "red"
                ax1.scatter([u], [v], c=col, s=36, edgecolors="k")
                ax1.annotate("", xy=(u_tip, v_tip), xytext=(u, v),
                             arrowprops=dict(arrowstyle="->", color="yellow", lw=1.8))
                ax1.text(u + 4, v - 4, f"id{rec['obj_id']}:{rec['m1_z_m']:.2f}m", color="white", fontsize=7,
                         bbox=dict(facecolor="black", alpha=0.55, pad=1))
            ax1.set_title(f"Real {raw_item['stem']}: Zero-Shot M1 Anchor & Normal", fontsize=10)
            ax1.axis("off")

            ax2.imshow(img_vis * 0.45 / 255.0)
            sc = None
            for b in range(len(n_m1)):
                pts = raw_batch["raw_pts_cam_list"][b]
                if len(pts) == 0:
                    continue
                res = np.abs((pts - pc_m1[b][None, :]) @ n_m1[b])
                u_p = ds.K[0, 0] * (pts[:, 0] / pts[:, 2]) + ds.K[0, 2]
                v_p = ds.K[1, 1] * (pts[:, 1] / pts[:, 2]) + ds.K[1, 2]
                sc = ax2.scatter(u_p, v_p, c=np.clip(res * 100.0, 0, 12), cmap="turbo", s=2.5)
            if sc is not None:
                plt.colorbar(sc, ax=ax2, fraction=0.03, label="Point-to-Plane Residual (cm)")
            ax2.set_title("Mask LiDAR Residuals to M1 Predicted Plane", fontsize=10)
            ax2.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, f"{raw_item['stem']}_m1.png"), dpi=140)
            plt.close(fig)

    summary = {
        "real_frames": len(ds),
        "real_instances": len(valid_preds),
        "m1_valid_rate": round(float(np.mean(np.array(valid_preds) >= 0.5)), 4),
        "m1_median_residual_mm": round(float(np.median(m1_med_res)), 2),
        "r3_median_residual_mm": round(float(np.median(r3_med_res)), 2),
        "m1_inlier_3cm": round(float(np.mean(m1_in3)), 4),
        "r3_inlier_3cm": round(float(np.mean(r3_in3)), 4),
        "m1_inlier_5cm": round(float(np.mean(m1_in5)), 4),
        "r3_inlier_5cm": round(float(np.mean(r3_in5)), 4),
        "clean_instance_count": len(clean_ang_diffs),
        "clean_m1_vs_r3_normal_mean_deg": round(float(np.mean(clean_ang_diffs)), 2) if clean_ang_diffs else None,
        "clean_m1_vs_r3_normal_p50_deg": round(float(np.percentile(clean_ang_diffs, 50)), 2) if clean_ang_diffs else None,
        "frame_000001_obj4_background_leak_case": obj4_report,
    }
    out_json = os.path.join(ROOT, "results/real_eval_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
