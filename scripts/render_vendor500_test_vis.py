"""Render all 101 vendor500 test frames + 25 dark99 OOD frames and build an offline interactive HTML gallery."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.geometry import normal_orient_toward_cam
from src.models.plan2_v2_models import FrustumDenseFusionPlaneNetV2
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


def fit_ransac_3d(pts_cam: np.ndarray, r_c: np.ndarray, z_init: float, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    if len(pts_cam) < 6:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64), float(z_init)
    z_p15 = float(np.percentile(pts_cam[:, 2], 15))
    fg = pts_cam[pts_cam[:, 2] <= (z_p15 + 0.80)]
    if len(fg) < 6:
        fg = pts_cam
    n_pts = len(fg)
    best_inliers = None
    best_cnt = -1
    iters = min(60, max(25, n_pts))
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
        return np.array([0.0, 0.0, -1.0], dtype=np.float64), float(z_init)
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
    return n, z_c


def err_color_rgb(ang: float) -> Tuple[float, float, float]:
    if ang < 3.0:
        return (0.13, 0.77, 0.37)
    if ang < 5.0:
        return (0.92, 0.70, 0.03)
    if ang < 10.0:
        return (0.98, 0.45, 0.09)
    return (0.94, 0.27, 0.27)


def plane_bev_segment(pc: np.ndarray, n: np.ndarray, half_w: float = 0.34) -> Tuple[np.ndarray, np.ndarray]:
    tx, tz = -n[2], n[0]
    norm = float(np.hypot(tx, tz))
    if norm < 1e-6:
        tx, tz = 1.0, 0.0
    else:
        tx, tz = tx / norm, tz / norm
    xs = np.array([pc[0] - half_w * tx, pc[0] + half_w * tx], dtype=np.float64)
    zs = np.array([pc[2] - half_w * tz, pc[2] + half_w * tz], dtype=np.float64)
    return xs, zs


def load_v2_model(ckpt_path: str, use_ctx: bool, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = FrustumDenseFusionPlaneNetV2(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=use_ctx).to(device)
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval()
    return m


def make_summary_plots(eval_json: Dict[str, Any], out_dir: str) -> None:
    plt.rcParams["axes.unicode_minus"] = False
    s = eval_json["suites"]["vendor500_test_recentered"]
    order = [
        ("M1_v2_wls_vendor500_recentered", "PureReal Rec\n(v2 WLS)", "#06B6D4"),
        ("M1_v2_wls_vendor500_raw", "PureReal Raw\n(v2 WLS)", "#F97316"),
        ("M1_v2_wls_prev_curated_synth", "Prev 90f+Synth\n(v2 WLS)", "#A855F7"),
        ("M1_v2_wls_ctx_prev_curated_synth", "Prev 90f+Synth\n(v2 WLS+Ctx)", "#EC4899"),
        ("M1_real_ft_v1_prev", "Prev v1\n(M1_real_ft)", "#94A3B8"),
        ("RANSAC-3D", "RANSAC-3D", "#22C55E"),
    ]
    labels = [x[1] for x in order]
    colors = [x[2] for x in order]
    ang_mean = [s[x[0]]["ang_mean_deg"] for x in order]
    ang_p95 = [s[x[0]]["ang_p95_deg"] for x in order]
    z_mae = [s[x[0]]["z_mae_mm"] for x in order]
    lt5 = [s[x[0]]["ang_lt_5deg_pct"] for x in order]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    for ax in axes:
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(axis="y", color="#334155", linestyle=":", alpha=0.7)

    x = np.arange(len(labels))
    w = 0.36
    b1 = axes[0].bar(x - w/2, ang_mean, w, color=colors, alpha=0.95, label="Mean")
    b2 = axes[0].bar(x + w/2, ang_p95, w, color=colors, alpha=0.45, edgecolor="white", linewidth=0.7, label="P95")
    for bar, v in zip(b1, ang_mean):
        axes[0].text(bar.get_x() + bar.get_width()/2, v + 0.3, f"{v:.2f}°", ha="center", va="bottom", color="white", fontsize=7.5, fontweight="bold")
    for bar, v in zip(b2, ang_p95):
        axes[0].text(bar.get_x() + bar.get_width()/2, v + 0.3, f"{v:.1f}°", ha="center", va="bottom", color="#CBD5E1", fontsize=7.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Normal Error (deg, lower better)", color="#E2E8F0")
    axes[0].set_title("vendor500 Test (101f / 2288 insts): Normal Mean & P95", color="white", fontsize=10, fontweight="bold")
    axes[0].legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="white", fontsize=8)

    b3 = axes[1].bar(x, lt5, 0.55, color=colors, alpha=0.9)
    for bar, v in zip(b3, lt5):
        axes[1].text(bar.get_x() + bar.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Instances < 5 deg (%)", color="#E2E8F0")
    axes[1].set_title("vendor500 Test: Pass Rate (< 5 deg)", color="white", fontsize=10, fontweight="bold")

    b4 = axes[2].bar(x, z_mae, 0.55, color=colors, alpha=0.9)
    for bar, v in zip(b4, z_mae):
        axes[2].text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.1f}mm", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Depth MAE (mm, lower better)", color="#E2E8F0")
    axes[2].set_title("vendor500 Test: Ray Depth MAE (mm)", color="white", fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary_vendor500_test.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    suites_k = [
        ("vendor500_test_recentered", "vendor500 Test (101f)"),
        ("curated_test_daylight", "Curated Daylight (30f)"),
        ("curated_test_dark99", "OOD Dark99 (25f)"),
    ]
    fig, ax = plt.subplots(figsize=(12, 4.4), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")
    ax.tick_params(colors="#E2E8F0", labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(axis="y", color="#334155", linestyle=":", alpha=0.7)

    m_keys = [
        ("M1_v2_wls_vendor500_recentered", "PureReal Rec (v2 WLS)", "#06B6D4"),
        ("M1_v2_wls_vendor500_raw", "PureReal Raw (v2 WLS)", "#F97316"),
        ("M1_v2_wls_prev_curated_synth", "Prev 90f+Synth (v2 WLS)", "#A855F7"),
        ("RANSAC-3D", "RANSAC-3D", "#22C55E"),
    ]
    gx = np.arange(len(suites_k))
    bw = 0.19
    for mi, (mk, ml, mc) in enumerate(m_keys):
        vals = [eval_json["suites"][sk][mk]["ang_mean_deg"] for sk, _ in suites_k]
        bars = ax.bar(gx + (mi - 1.5) * bw, vals, bw, color=mc, alpha=0.92, label=ml)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.15, f"{v:.2f}°", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels([sl for _, sl in suites_k], fontsize=10)
    ax.set_ylabel("Mean Normal Error (deg)", color="#E2E8F0")
    ax.set_title("Cross-Suite Mean Normal Error Comparison (Lower Better)", color="white", fontsize=11, fontweight="bold")
    ax.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="white", fontsize=8.5, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary_cross_suite.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


@torch.no_grad()
def render_suite(
    suite_key: str,
    data_dir: str,
    split: str,
    models: Dict[str, torch.nn.Module],
    out_dir: str,
    device: torch.device,
) -> List[Dict[str, Any]]:
    sub_dir = os.path.join(out_dir, suite_key)
    os.makedirs(sub_dir, exist_ok=True)

    ds = CuratedBaleDataset(data_dir, split=split, augment=False, is_real=True, enable_geo_aug=False, seed=42)
    splits_json = json.load(open(os.path.join(data_dir, "splits.json")))
    ep_map = splits_json.get("episode_map", {})
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_curated_batch)
    rng = np.random.default_rng(12345)

    records: List[Dict[str, Any]] = []
    K = ds.K

    for fi, batch in enumerate(loader):
        stem = ds.stems[fi]
        ep = ep_map.get(stem, "unknown")
        ep_short = ep.split("_")[-1] if "_" in ep else ep

        img_path = os.path.join(data_dir, "images", f"{stem}{ds.img_ext}")
        msk_path = os.path.join(data_dir, "masks", f"{stem}_inst.png")
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (ds.W, ds.H)), cv2.COLOR_BGR2RGB)
        inst_mask = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
        if (inst_mask.shape[1], inst_mask.shape[0]) != (ds.W, ds.H):
            inst_mask = cv2.resize(inst_mask, (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)

        if batch.get("empty", False):
            continue

        batch_dev = move_batch(batch, device)
        preds_all = {}
        for mkey, m in models.items():
            p = m(batch_dev, return_aux=False)
            preds_all[mkey] = {
                "n_cam": p["n_cam"].cpu().numpy(),
                "z_c": p["z_c"].cpu().numpy(),
                "alpha": p["alpha"].cpu().numpy(),
                "prob": torch.sigmoid(p["valid_logit"]).cpu().numpy(),
            }

        n_gt = batch["n_cam_gt"].numpy()
        z_gt = batch["z_c_gt"].numpy()
        r_c = batch["r_c"].numpy()
        z_init = batch["z_init"].numpy()
        anchor_2d = batch["anchor_2d"].numpy()
        sup_reg = batch["supervise_reg"].numpy() > 0.5
        valid_gt = batch["valid_gt"].numpy() > 0.5
        oids = batch["obj_ids"]
        raw_pts_list = batch["raw_pts_cam_list"]

        ran_n = np.zeros_like(n_gt)
        ran_z = np.zeros_like(z_gt)
        for i in range(len(oids)):
            ran_n[i], ran_z[i] = fit_ransac_3d(raw_pts_list[i], r_c[i], float(z_init[i]), rng)
        preds_all["ransac"] = {"n_cam": ran_n, "z_c": ran_z, "alpha": np.full(len(oids), np.nan), "prob": np.ones(len(oids))}

        reg_idx = np.nonzero(sup_reg & valid_gt)[0]
        if len(reg_idx) == 0:
            continue

        m_stats = {}
        per_inst_rec_ang = {}
        for mkey in ["rec", "raw", "prev", "ransac"]:
            angs, dzs, zbias = [], [], []
            for i in reg_idx:
                ni = preds_all[mkey]["n_cam"][i]
                zi = float(preds_all[mkey]["z_c"][i])
                ang = float(np.degrees(np.arccos(np.clip(np.dot(ni, n_gt[i]), -1.0, 1.0))))
                dz = (zi - float(z_gt[i])) * 1000.0
                angs.append(ang)
                dzs.append(abs(dz))
                zbias.append(dz)
                if mkey == "rec":
                    per_inst_rec_ang[i] = ang
            m_stats[mkey] = {
                "ang_mean": round(float(np.mean(angs)), 2),
                "ang_p50": round(float(np.percentile(angs, 50)), 2),
                "ang_p95": round(float(np.percentile(angs, 95)), 2),
                "z_mae": round(float(np.mean(dzs)), 1),
                "z_bias": round(float(np.mean(zbias)), 1),
                "alpha": round(float(np.nanmean(preds_all[mkey]["alpha"][reg_idx])), 2) if mkey != "ransac" else None,
            }

        fig, (ax_rgb, ax_bev) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=105, gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.patch.set_facecolor("#0F172A")

        overlay = img_rgb.astype(np.float32) / 255.0
        for i in reg_idx:
            oid = int(oids[i])
            col = np.array(err_color_rgb(per_inst_rec_ang[i]), dtype=np.float32)
            bm = inst_mask == (oid + 1)
            overlay[bm] = overlay[bm] * 0.65 + col * 0.35
        overlay_u8 = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
        for i in reg_idx:
            oid = int(oids[i])
            col = err_color_rgb(per_inst_rec_ang[i])
            c255 = tuple(int(c * 255) for c in col)
            bm = (inst_mask == (oid + 1)).astype(np.uint8)
            cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay_u8, cnts, -1, c255, 1)

        ax_rgb.imshow(overlay_u8)
        for i in reg_idx:
            oid = int(oids[i])
            uc, vc = float(anchor_2d[i, 0]), float(anchor_2d[i, 1])
            ang = per_inst_rec_ang[i]
            pc_g = float(z_gt[i]) * r_c[i]
            tip_g = pc_g + 0.32 * n_gt[i]
            if tip_g[2] > 0.1:
                ug = K[0, 0] * tip_g[0] / tip_g[2] + K[0, 2]
                vg = K[1, 1] * tip_g[1] / tip_g[2] + K[1, 2]
                ax_rgb.plot([uc, ug], [vc, vg], color="#FFFFFF", lw=1.6, alpha=0.85)
            pc_p = float(preds_all["rec"]["z_c"][i]) * r_c[i]
            tip_p = pc_p + 0.32 * preds_all["rec"]["n_cam"][i]
            if tip_p[2] > 0.1:
                up = K[0, 0] * tip_p[0] / tip_p[2] + K[0, 2]
                vp = K[1, 1] * tip_p[1] / tip_p[2] + K[1, 2]
                ax_rgb.plot([uc, up], [vc, vp], color="#00F0FF", lw=1.4, alpha=0.95)
            ax_rgb.text(
                uc, vc, f"{oid}:{ang:.1f}°",
                color="white", fontsize=6.5, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="#000000", ec=err_color_rgb(ang), lw=0.7, alpha=0.68),
            )
        ax_rgb.set_xlim(0, ds.W)
        ax_rgb.set_ylim(ds.H, 0)
        ax_rgb.axis("off")
        ax_rgb.set_title(
            "RGB + PureReal Rec Error | Green<3° Yellow 3-5° Orange 5-10° Red>10° (Arrows: White=GT, Cyan=Rec)",
            color="#E2E8F0", fontsize=8.6, pad=6,
        )

        ax_bev.set_facecolor("#0B1120")
        all_xs, all_zs = [], []
        for i in reg_idx:
            pts = raw_pts_list[i]
            if len(pts) > 0:
                step = max(1, len(pts) // 80)
                ps = pts[::step]
                ax_bev.scatter(ps[:, 0], ps[:, 2], s=2.2, c="#64748B", alpha=0.38, edgecolors="none")
                all_xs.extend(ps[:, 0].tolist())
                all_zs.extend(ps[:, 2].tolist())

        for idx_loop, i in enumerate(reg_idx):
            lbl_gt = "GT (Recentered)" if idx_loop == 0 else None
            lbl_rec = "PureReal Rec (v2 WLS)" if idx_loop == 0 else None
            lbl_raw = "PureReal Raw (v2 WLS)" if idx_loop == 0 else None
            lbl_prev = "Prev 90f+Synth (v2 WLS)" if idx_loop == 0 else None

            pc_g = float(z_gt[i]) * r_c[i]
            xg, zg = plane_bev_segment(pc_g, n_gt[i], half_w=0.34)
            ax_bev.plot(xg, zg, color="#22C55E", lw=3.0, alpha=0.92, label=lbl_gt)

            pc_rec = float(preds_all["rec"]["z_c"][i]) * r_c[i]
            xr, zr = plane_bev_segment(pc_rec, preds_all["rec"]["n_cam"][i], half_w=0.32)
            ax_bev.plot(xr, zr, color="#06B6D4", lw=2.0, alpha=0.95, label=lbl_rec)

            pc_raw = float(preds_all["raw"]["z_c"][i]) * r_c[i]
            xrw, zrw = plane_bev_segment(pc_raw, preds_all["raw"]["n_cam"][i], half_w=0.30)
            ax_bev.plot(xrw, zrw, color="#F97316", lw=1.4, ls="--", alpha=0.85, label=lbl_raw)

            pc_pr = float(preds_all["prev"]["z_c"][i]) * r_c[i]
            xp, zp = plane_bev_segment(pc_pr, preds_all["prev"]["n_cam"][i], half_w=0.28)
            ax_bev.plot(xp, zp, color="#C084FC", lw=1.2, ls=":", alpha=0.85, label=lbl_prev)

            all_xs.append(float(pc_g[0]))
            all_zs.append(float(pc_g[2]))

        if all_xs:
            x_lo, x_hi = float(np.percentile(all_xs, 1)) - 0.6, float(np.percentile(all_xs, 99)) + 0.6
            z_lo, z_hi = max(0.0, float(np.percentile(all_zs, 1)) - 0.6), float(np.percentile(all_zs, 99)) + 0.6
            ax_bev.set_xlim(x_lo, x_hi)
            ax_bev.set_ylim(z_lo, z_hi)
        ax_bev.set_aspect("equal", adjustable="datalim")
        ax_bev.grid(True, color="#1E293B", ls=":", lw=0.8)
        ax_bev.tick_params(colors="#CBD5E1", labelsize=8)
        for sp in ax_bev.spines.values():
            sp.set_color("#334155")
        ax_bev.set_xlabel("X_cam (m)", color="#CBD5E1", fontsize=8.5)
        ax_bev.set_ylabel("Z_cam (m, sensor at bottom)", color="#CBD5E1", fontsize=8.5)
        ax_bev.set_title("Top-Down BEV Plane Comparison (All Valid Bales in Frame)", color="#E2E8F0", fontsize=8.6, pad=6)
        ax_bev.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="white", framealpha=0.88)

        fig.suptitle(
            f"[{suite_key} | ep_{ep_short}]  {stem}  ({len(reg_idx)} bales)   ||   "
            f"Rec: {m_stats['rec']['ang_mean']:.2f}° / {m_stats['rec']['z_mae']:.1f}mm (a={m_stats['rec']['alpha']:.2f})   |   "
            f"Raw: {m_stats['raw']['ang_mean']:.2f}° / {m_stats['raw']['z_mae']:.1f}mm   |   "
            f"Prev: {m_stats['prev']['ang_mean']:.2f}° / {m_stats['prev']['z_mae']:.1f}mm   |   "
            f"RANSAC: {m_stats['ransac']['ang_mean']:.2f}° / {m_stats['ransac']['z_mae']:.1f}mm",
            color="white", fontsize=9.6, fontweight="bold", y=0.985,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.945])
        rel_img = f"{suite_key}/{stem}.jpg"
        fig.savefig(os.path.join(out_dir, rel_img), dpi=105, pil_kwargs={"quality": 88}, facecolor=fig.get_facecolor())
        plt.close(fig)

        records.append({
            "suite": suite_key,
            "stem": stem,
            "episode": ep,
            "ep_short": ep_short,
            "n_bales": int(len(reg_idx)),
            "img": rel_img,
            "rec": m_stats["rec"],
            "raw": m_stats["raw"],
            "prev": m_stats["prev"],
            "ransac": m_stats["ransac"],
            "gain_vs_raw_deg": round(m_stats["raw"]["ang_mean"] - m_stats["rec"]["ang_mean"], 2),
            "gain_vs_prev_deg": round(m_stats["prev"]["ang_mean"] - m_stats["rec"]["ang_mean"], 2),
        })

        if (fi + 1) % 25 == 0 or (fi + 1) == len(ds):
            print(f"  Rendered {suite_key}: {fi + 1}/{len(ds)}", flush=True)

    return records


def write_index_html(eval_json: Dict[str, Any], records: List[Dict[str, Any]], out_dir: str) -> None:
    s_vrec = eval_json["suites"]["vendor500_test_recentered"]
    s_day = eval_json["suites"]["curated_test_daylight"]
    s_dark = eval_json["suites"]["curated_test_dark99"]

    model_rows = [
        ("M1_v2_wls_vendor500_recentered", "PureReal Recentered (v2 WLS, 新)"),
        ("M1_v2_wls_vendor500_raw", "PureReal Raw (v2 WLS, 新)"),
        ("M1_v2_wls_prev_curated_synth", "Prev 90f+Synth (v2 WLS)"),
        ("M1_v2_wls_ctx_prev_curated_synth", "Prev 90f+Synth (v2 WLS+Ctx)"),
        ("M1_real_ft_v1_prev", "Prev v1 (M1_real_ft)"),
        ("RANSAC-3D", "RANSAC-3D (几何基线)"),
    ]

    table_html = []
    for mk, label in model_rows:
        rv = s_vrec[mk]
        rd = s_day[mk]
        rk = s_dark[mk]
        hl = ' class="hl"' if mk == "M1_v2_wls_vendor500_recentered" else ""
        alp_s = f"{rv['mean_alpha']:.3f}" if rv["mean_alpha"] is not None else "—"
        table_html.append(
            f"<tr{hl}><td>{label}</td>"
            f"<td><b>{rv['ang_mean_deg']:.2f}°</b> ({rv['ang_p50_deg']:.2f}° / {rv['ang_p95_deg']:.1f}°)</td>"
            f"<td>{rv['ang_lt_5deg_pct']:.1f}%</td>"
            f"<td>{rv['z_mae_mm']:.1f} mm ({rv['z_bias_mm']:+.1f})</td>"
            f"<td>{rd['ang_mean_deg']:.2f}° / {rd['z_mae_mm']:.1f} mm</td>"
            f"<td>{rd.get('valid_auroc', '-')} / {rd.get('fpB_pct', '-')}%</td>"
            f"<td><b>{rk['ang_mean_deg']:.2f}°</b> / {rk['z_mae_mm']:.1f} mm</td>"
            f"<td>{alp_s}</td></tr>"
        )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Cotton Plane Regression — 500帧纯真实标注 A/B 测试可视化</title>
<style>
  :root {{ --bg:#0b1120; --card:#111c33; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --cyan:#06b6d4; --orange:#f97316; --green:#22c55e; --purple:#c084fc; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei",system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:18px 26px; background:#0f172a; border-bottom:1px solid var(--border); }}
  header h1 {{ margin:0 0 6px 0; font-size:20px; }}
  header p {{ margin:0; color:var(--muted); font-size:13px; }}
  .wrap {{ max-width:1680px; margin:0 auto; padding:18px 22px 48px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .card .k {{ font-size:12px; color:var(--muted); }}
  .card .v {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .card .sub {{ font-size:12px; color:#cbd5e1; margin-top:4px; }}
  .plots {{ display:grid; grid-template-columns:1.35fr 1fr; gap:14px; margin-bottom:18px; }}
  .plots img {{ width:100%; border-radius:10px; border:1px solid var(--border); cursor:pointer; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; margin-bottom:20px; font-size:13px; }}
  th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#172554; color:#e0f2fe; font-weight:600; }}
  tr.hl {{ background:rgba(6,182,212,0.12); }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:var(--card); padding:12px 14px; border-radius:10px; border:1px solid var(--border); margin-bottom:14px; position:sticky; top:0; z-index:20; }}
  .controls select, .controls input {{ background:#0f172a; color:var(--text); border:1px solid #334155; border-radius:6px; padding:6px 10px; font-size:13px; }}
  .controls .cnt {{ margin-left:auto; color:var(--muted); font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(520px,1fr)); gap:14px; }}
  .item {{ background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; transition:border-color 0.15s; }}
  .item:hover {{ border-color:var(--cyan); }}
  .item img {{ width:100%; display:block; cursor:pointer; }}
  .meta {{ padding:9px 12px; display:flex; flex-wrap:wrap; gap:8px 14px; font-size:12px; align-items:center; }}
  .badge {{ padding:2px 7px; border-radius:999px; font-weight:600; font-size:11px; }}
  .b-rec {{ background:rgba(6,182,212,0.18); color:#67e8f9; }}
  .b-raw {{ background:rgba(249,115,22,0.18); color:#fdba74; }}
  .b-prev {{ background:rgba(192,132,252,0.18); color:#e9d5ff; }}
  .b-ran {{ background:rgba(34,197,94,0.18); color:#86efac; }}
  .modal {{ display:none; position:fixed; inset:0; background:rgba(2,6,23,0.92); z-index:100; align-items:center; justify-content:center; flex-direction:column; padding:18px; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:96vw; max-height:84vh; border-radius:8px; border:1px solid #334155; }}
  .modal .bar {{ margin-top:10px; display:flex; gap:12px; align-items:center; font-size:13px; color:#cbd5e1; }}
  .modal button {{ background:#1e293b; color:white; border:1px solid #475569; padding:6px 14px; border-radius:6px; cursor:pointer; }}
  .modal button:hover {{ background:#334155; }}
  @media (max-width: 1000px) {{ .plots {{ grid-template-columns:1fr; }} .grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>棉包平面回归 — 500 帧纯真实人工标注 A/B 测试可视化面板</h1>
  <p>严格 Episode 隔离（339 训 / 60 验 / 101 测，ImageNet ResNet18 起步，零合成混合） | 共渲染 101 帧留出实采测试集 + 25 帧暗库 OOD 测试集（126 帧）</p>
</header>
<div class="wrap">
  <div class="cards">
    <div class="card">
      <div class="k">vendor500 测试集 (101帧 / 2,288包)</div>
      <div class="v" style="color:var(--cyan)">5.42° / P95 14.9°</div>
      <div class="sub">PureReal Recentered 领先 Raw 0.82°、领先既往模型 2.86°、反超 RANSAC (6.13°)</div>
    </div>
    <div class="card">
      <div class="k">A/B 居中收益 (暗库 OOD 25帧)</div>
      <div class="v" style="color:var(--green)">3.76° vs 5.14°</div>
      <div class="sub">Recentered &lt;5° 达标率 80.4% vs Raw 47.4%，深度 7.8mm vs 9.0mm</div>
    </div>
    <div class="card">
      <div class="k">纯真实暴露短板 #1：valid=0 缺失</div>
      <div class="v" style="color:var(--orange)">fpB = 97.9%</div>
      <div class="sub">500 帧训练仅 32 个空点云 null、0 个 valid=0 破包，需后续补负样本</div>
    </div>
    <div class="card">
      <div class="k">纯真实暴露短板 #2：WLS alpha 偏低</div>
      <div class="v" style="color:var(--purple)">alpha = 0.44</div>
      <div class="sub">相比既往模型 alpha=0.86，干净包 (daylight/dark99) 几何精度仍有提升空间</div>
    </div>
  </div>

  <div class="plots">
    <img src="summary_vendor500_test.png" onclick="openDirect(this.src, 'vendor500 测试集总览对比')" />
    <img src="summary_cross_suite.png" onclick="openDirect(this.src, '跨测试集法向误差对比')" />
  </div>

  <table>
    <thead>
      <tr>
        <th>模型 / 基线</th>
        <th>vendor500 Test 法向 (P50/P95)</th>
        <th>vendor500 &lt;5°</th>
        <th>vendor500 深度 MAE (偏置)</th>
        <th>Curated Daylight (30f)</th>
        <th>Daylight AUROC / fpB</th>
        <th>OOD Dark99 (25f)</th>
        <th>WLS alpha</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_html)}
    </tbody>
  </table>

  <div class="controls">
    <label>测试集:
      <select id="fSuite">
        <option value="all">全部 (126 帧)</option>
        <option value="vendor500_test" selected>vendor500 留出测试集 (101 帧)</option>
        <option value="dark99_ood">暗库 OOD 测试集 (25 帧)</option>
      </select>
    </label>
    <label>Episode:
      <select id="fEp"><option value="all">全部 Episode</option></select>
    </label>
    <label>排序:
      <select id="fSort">
        <option value="stem">按帧序号</option>
        <option value="rec_desc">按 Rec 法向误差降序 (看最难帧)</option>
        <option value="rec_asc">按 Rec 法向误差升序 (看最好帧)</option>
        <option value="gain_raw">按 Rec 领先 Raw 幅度降序</option>
        <option value="gain_prev">按 Rec 领先 Prev 幅度降序</option>
        <option value="z_desc">按 Rec 深度误差降序</option>
      </select>
    </label>
    <input id="fSearch" type="text" placeholder="搜索帧名如 000080..." />
    <span class="cnt" id="cntInfo"></span>
  </div>

  <div class="grid" id="grid"></div>
</div>

<div class="modal" id="modal" onclick="if(event.target===this) closeModal()">
  <img id="mImg" src="" />
  <div class="bar">
    <button onclick="stepModal(-1)">← 上一帧</button>
    <span id="mCaption"></span>
    <button onclick="stepModal(1)">下一帧 →</button>
    <button onclick="closeModal()">关闭 (Esc)</button>
  </div>
</div>

<script>
const DATA = {json.dumps(records, ensure_ascii=False)};
let filtered = [];
let curIdx = -1;

const fSuite = document.getElementById("fSuite");
const fEp = document.getElementById("fEp");
const fSort = document.getElementById("fSort");
const fSearch = document.getElementById("fSearch");
const grid = document.getElementById("grid");
const cntInfo = document.getElementById("cntInfo");

function populateEps() {{
  const s = fSuite.value;
  const eps = [...new Set(DATA.filter(d => s === "all" || d.suite === s).map(d => d.ep_short))].sort();
  fEp.innerHTML = '<option value="all">全部 Episode</option>' + eps.map(e => `<option value="${{e}}">ep_${{e}}</option>`).join("");
}}

function render() {{
  const s = fSuite.value;
  const ep = fEp.value;
  const q = fSearch.value.trim().toLowerCase();
  filtered = DATA.filter(d => (s === "all" || d.suite === s) && (ep === "all" || d.ep_short === ep) && (!q || d.stem.toLowerCase().includes(q)));
  const mode = fSort.value;
  filtered.sort((a, b) => {{
    if (mode === "rec_desc") return b.rec.ang_mean - a.rec.ang_mean;
    if (mode === "rec_asc") return a.rec.ang_mean - b.rec.ang_mean;
    if (mode === "gain_raw") return b.gain_vs_raw_deg - a.gain_vs_raw_deg;
    if (mode === "gain_prev") return b.gain_vs_prev_deg - a.gain_vs_prev_deg;
    if (mode === "z_desc") return b.rec.z_mae - a.rec.z_mae;
    return a.stem.localeCompare(b.stem);
  }});
  cntInfo.textContent = `显示 ${{filtered.length}} / ${{DATA.length}} 帧（点击任意图片放大，支持 ←/→ 切换）`;
  grid.innerHTML = filtered.map((d, idx) => `
    <div class="item">
      <img src="${{d.img}}" loading="lazy" onclick="openModal(${{idx}})" />
      <div class="meta">
        <b>${{d.stem}}</b> <span style="color:#94a3b8">[ep_${{d.ep_short}} · ${{d.n_bales}}包]</span>
        <span class="badge b-rec">Rec ${{d.rec.ang_mean}}° / ${{d.rec.z_mae}}mm</span>
        <span class="badge b-raw">Raw ${{d.raw.ang_mean}}° / ${{d.raw.z_mae}}mm</span>
        <span class="badge b-prev">Prev ${{d.prev.ang_mean}}°</span>
        <span class="badge b-ran">RANSAC ${{d.ransac.ang_mean}}°</span>
      </div>
    </div>
  `).join("");
}}

function openModal(idx) {{
  curIdx = idx;
  const d = filtered[idx];
  document.getElementById("mImg").src = d.img;
  document.getElementById("mCaption").textContent = `${{idx+1}}/${{filtered.length}} | ${{d.stem}} [ep_${{d.ep_short}}] | Rec ${{d.rec.ang_mean}}°/${{d.rec.z_mae}}mm vs Raw ${{d.raw.ang_mean}}° vs Prev ${{d.prev.ang_mean}}° vs RANSAC ${{d.ransac.ang_mean}}°`;
  document.getElementById("modal").classList.add("open");
}}
function openDirect(src, cap) {{
  curIdx = -1;
  document.getElementById("mImg").src = src;
  document.getElementById("mCaption").textContent = cap;
  document.getElementById("modal").classList.add("open");
}}
function closeModal() {{ document.getElementById("modal").classList.remove("open"); }}
function stepModal(delta) {{
  if (curIdx < 0 || !filtered.length) return;
  openModal((curIdx + delta + filtered.length) % filtered.length);
}}
document.addEventListener("keydown", e => {{
  if (!document.getElementById("modal").classList.contains("open")) return;
  if (e.key === "Escape") closeModal();
  if (e.key === "ArrowLeft") stepModal(-1);
  if (e.key === "ArrowRight") stepModal(1);
}});
fSuite.addEventListener("change", () => {{ populateEps(); render(); }});
fEp.addEventListener("change", render);
fSort.addEventListener("change", render);
fSearch.addEventListener("input", render);
populateEps();
render();
</script>
</body>
</html>
"""
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(PROJECT_ROOT, "results_vendor500_pure_real", "vis")
    os.makedirs(out_dir, exist_ok=True)

    eval_json = json.load(open(os.path.join(PROJECT_ROOT, "results_vendor500_pure_real", "eval_vendor500_pure_real.json")))
    make_summary_plots(eval_json, out_dir)

    models = {
        "rec": load_v2_model(os.path.join(PROJECT_ROOT, "checkpoints_vendor500_pure_real/M1_v2_wls_vendor500_recentered_best.pt"), False, device),
        "raw": load_v2_model(os.path.join(PROJECT_ROOT, "checkpoints_vendor500_pure_real/M1_v2_wls_vendor500_raw_best.pt"), False, device),
        "prev": load_v2_model(os.path.join(PROJECT_ROOT, "checkpoints_v2/M1_v2_wls_best.pt"), False, device),
    }

    records = []
    records.extend(render_suite("vendor500_test", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), "test", models, out_dir, device))
    records.extend(render_suite("dark99_ood", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_dark99", models, out_dir, device))

    with open(os.path.join(out_dir, "per_frame_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    write_index_html(eval_json, records, out_dir)
    print(f"\nALL RENDERED: {len(records)} frames in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
