#!/usr/bin/env python3
"""Render 2x2 diagnostic visualizations for all 125 test frames across test_daylight, test_dark99, and test_synth."""

from __future__ import annotations

import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_models import FrustumDenseFusionPlaneNet
from src.real_dataset import CuratedBaleDataset, collate_curated_batch

CURATED_DIR = os.path.join(PROJECT_ROOT, "data/real_v13_curated")
SYNTH_DIR = os.path.join(PROJECT_ROOT, "data/bale_v13_synth")
OUT_VIS_DIR = os.path.join(PROJECT_ROOT, "results_real_ft/test_vis")
CKPT_SYNTH = os.path.join(PROJECT_ROOT, "checkpoints/M1_best.pt")
CKPT_FT = os.path.join(PROJECT_ROOT, "checkpoints_real_ft/M1_real_ft_best.pt")

TENSOR_KEYS = [
    "images", "img_idx", "anchor_2d", "r_c", "R_frustum", "z_init",
    "pt_feat", "pt_uv_grid", "pt_valid", "pt_cam_sample", "aux_lbl",
    "roi_grid", "roi_mask", "n_cam_gt", "z_c_gt", "pc_cam_gt", "valid_gt",
]


def build_base_canvas(img_rgb_01: np.ndarray, inst_mask: np.ndarray, insts: List[Dict[str, Any]]) -> np.ndarray:
    """Draw thin status-colored instance contours onto uint8 RGB canvas."""
    canvas = np.clip(img_rgb_01 * 255.0, 0, 255).astype(np.uint8).copy()
    for inst in insts:
        oid = int(inst["obj_id"])
        m = (inst_mask == (oid + 1)).astype(np.uint8)
        if not np.any(m):
            continue
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if inst["supervise_reg"] > 0.5:
            col = (40, 235, 40)
        elif inst["supervise_valid"] > 0.5:
            col = (240, 60, 60)
        else:
            col = (190, 190, 190)
        cv2.drawContours(canvas, contours, -1, col, 1, lineType=cv2.LINE_AA)
    return canvas


def proj_uv(p_cam: np.ndarray, K: np.ndarray) -> Optional[Tuple[float, float]]:
    if p_cam[2] <= 0.15:
        return None
    u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
    return u, v


def draw_model_panel(
    ax: plt.Axes,
    canvas: np.ndarray,
    K: np.ndarray,
    W: int,
    H: int,
    insts: List[Dict[str, Any]],
    preds: Dict[str, np.ndarray],
    pred_color: str,
    model_label: str,
) -> Dict[str, Optional[float]]:
    ax.imshow(canvas)
    angs: List[float] = []
    deps: List[float] = []
    pass_a: List[int] = []
    fp_b: List[int] = []

    for j, inst in enumerate(insts):
        oid = int(inst["obj_id"])
        sup_reg = inst["supervise_reg"] > 0.5
        sup_val = inst["supervise_valid"] > 0.5
        u_c, v_c = float(inst["anchor_2d"][0]), float(inst["anchor_2d"][1])

        n_p = preds["n_cam"][j].astype(np.float64)
        n_p /= (np.linalg.norm(n_p) + 1e-12)
        if n_p[2] > 0:
            n_p = -n_p
        p_p = preds["p_c"][j].astype(np.float64)
        z_p = float(preds["z_c"][j])
        vp = float(preds["vp"][j])

        # Anchor dot
        dot_col = "#33FF33" if vp >= 0.5 else "#FF3333"
        ax.scatter([u_c], [v_c], c=dot_col, s=22, edgecolors="black", linewidths=0.55, zorder=5)

        # GT normal if supervised
        if sup_reg:
            n_gt = inst["n_cam_gt"].astype(np.float64)
            p_gt = inst["pc_cam_gt"].astype(np.float64)
            z_gt = float(inst["z_c_gt"])
            ang = float(np.degrees(np.arccos(np.clip(np.dot(n_p, n_gt), -1.0, 1.0))))
            d_mm = abs(z_p - z_gt) * 1000.0
            angs.append(ang)
            deps.append(d_mm)
            pass_a.append(1 if vp >= 0.5 else 0)

            gt0 = proj_uv(p_gt, K)
            gt1 = proj_uv(p_gt + 0.34 * n_gt, K)
            if gt0 is not None and gt1 is not None:
                ax.plot([gt0[0], gt1[0]], [gt0[1], gt1[1]], color="#32FF32", lw=1.5, alpha=0.85, zorder=4)
        elif sup_val:
            fp_b.append(1 if vp >= 0.5 else 0)

        # Predicted normal arrow
        pr0 = proj_uv(p_p, K)
        pr1 = proj_uv(p_p + 0.36 * n_p, K)
        if pr0 is not None and pr1 is not None:
            ls = "-" if vp >= 0.5 else "--"
            ax.plot([pr0[0], pr1[0]], [pr0[1], pr1[1]], color=pred_color, linestyle=ls, lw=1.9, alpha=0.95, zorder=6)

        # Concise annotation avoiding clutter on dense scenes
        tx = np.clip(u_c + 4.0, 4.0, W - 56.0)
        ty = np.clip(v_c - 4.0, 10.0, H - 6.0)
        if sup_reg:
            ec = "#32FF32" if vp >= 0.5 else "#FF4444"
            ax.text(
                tx, ty, f"#{oid}:{ang:.1f}°|{vp:.2f}",
                color="white", fontsize=6.0, zorder=7,
                bbox=dict(facecolor=(0, 0, 0, 0.58), edgecolor=ec, lw=0.6, pad=0.8),
            )
        elif sup_val:
            ec = "#FF4444" if vp >= 0.5 else "#888888"
            ax.text(
                tx, ty, f"#{oid}:INV|{vp:.2f}",
                color="#FFD0D0", fontsize=5.8, zorder=7,
                bbox=dict(facecolor=(0.15, 0, 0, 0.58), edgecolor=ec, lw=0.6, pad=0.8),
            )
        else:
            ax.text(tx, ty, f"{oid}", color="#E0E0E0", fontsize=5.0, alpha=0.7, zorder=6)

    mean_ang = float(np.mean(angs)) if angs else None
    mean_dep = float(np.mean(deps)) if deps else None
    pa_rate = float(np.mean(pass_a)) if pass_a else None
    fpb_rate = float(np.mean(fp_b)) if fp_b else None

    ang_s = f"{mean_ang:.2f}°" if mean_ang is not None else "N/A"
    dep_s = f"{mean_dep:.1f}mm" if mean_dep is not None else "N/A"
    pa_s = f"{pa_rate * 100:.0f}%" if pa_rate is not None else "N/A"
    fp_s = f"{fpb_rate * 100:.0f}%" if fpb_rate is not None else "N/A"
    ax.set_title(
        f"{model_label} | reg_N={len(angs)} meanAng={ang_s} zMAE={dep_s} | passA={pa_s} fpB={fp_s}",
        fontsize=9.5,
    )
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    return {
        "n_reg": len(angs),
        "n_inv": len(fp_b),
        "mean_ang_deg": round(mean_ang, 3) if mean_ang is not None else None,
        "z_mae_mm": round(mean_dep, 2) if mean_dep is not None else None,
        "pass_a": round(pa_rate, 4) if pa_rate is not None else None,
        "fp_b": round(fpb_rate, 4) if fpb_rate is not None else None,
    }


def draw_residual_panel(
    ax: plt.Axes,
    fig: plt.Figure,
    img_disp: np.ndarray,
    K: np.ndarray,
    W: int,
    H: int,
    insts: List[Dict[str, Any]],
    preds_ft: Dict[str, np.ndarray],
) -> Optional[float]:
    ax.imshow(np.clip(img_disp * 0.45, 0.0, 1.0))
    all_u, all_v, all_r = [], [], []
    per_inst_med = []

    for j, inst in enumerate(insts):
        pts = inst["raw_pts_cam"].astype(np.float64)
        if len(pts) == 0:
            continue
        n_ft = preds_ft["n_cam"][j].astype(np.float64)
        n_ft /= (np.linalg.norm(n_ft) + 1e-12)
        p_ft = preds_ft["p_c"][j].astype(np.float64)
        res_m = np.abs((pts - p_ft[None, :]) @ n_ft)
        if inst["supervise_reg"] > 0.5:
            per_inst_med.append(float(np.median(res_m) * 1000.0))

        u_p = K[0, 0] * (pts[:, 0] / np.maximum(pts[:, 2], 1e-3)) + K[0, 2]
        v_p = K[1, 1] * (pts[:, 1] / np.maximum(pts[:, 2], 1e-3)) + K[1, 2]
        ok = (u_p >= 0) & (u_p < W) & (v_p >= 0) & (v_p < H)
        if np.any(ok):
            all_u.append(u_p[ok])
            all_v.append(v_p[ok])
            all_r.append(np.clip(res_m[ok] * 100.0, 0.0, 12.0))

    if all_u:
        sc = ax.scatter(
            np.concatenate(all_u),
            np.concatenate(all_v),
            c=np.concatenate(all_r),
            cmap="turbo",
            vmin=0.0,
            vmax=12.0,
            s=2.2,
            alpha=0.9,
        )
        fig.colorbar(sc, ax=ax, fraction=0.028, pad=0.02, label="Residual (cm)")

    med_mm = float(np.median(per_inst_med)) if per_inst_med else None
    med_s = f"{med_mm:.1f}mm" if med_mm is not None else "N/A"
    ax.set_title(f"M1_real_ft Point-to-Plane Residual (valid1 med={med_s})", fontsize=9.5)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return round(med_mm, 2) if med_mm is not None else None


def draw_bev_panel(
    ax: plt.Axes,
    insts: List[Dict[str, Any]],
    preds_sy: Dict[str, np.ndarray],
    preds_ft: Dict[str, np.ndarray],
) -> None:
    anchor_xz = []
    for j, inst in enumerate(insts):
        anchor_xz.append([float(preds_ft["p_c"][j][0]), float(preds_ft["p_c"][j][2])])
        if inst["supervise_reg"] > 0.5:
            anchor_xz.append([float(inst["pc_cam_gt"][0]), float(inst["pc_cam_gt"][2])])
    axz = np.array(anchor_xz, dtype=np.float64) if anchor_xz else np.array([[0.0, 3.0]])
    x_lo, x_hi = np.percentile(axz[:, 0], [2, 98])
    z_lo, z_hi = np.percentile(axz[:, 1], [2, 98])
    z_max_pts = float(z_hi + 1.4)

    xs_pts, zs_pts = [], []
    for inst in insts:
        pts = inst["raw_pts_cam"]
        if len(pts) == 0:
            continue
        sub = pts[:: max(1, len(pts) // 80)]
        ok = (sub[:, 2] >= 0.25) & (sub[:, 2] <= z_max_pts)
        if np.any(ok):
            xs_pts.append(sub[ok, 0])
            zs_pts.append(sub[ok, 2])
    if xs_pts:
        ax.scatter(np.concatenate(xs_pts), np.concatenate(zs_pts), s=2.5, c="#5C7CAA", alpha=0.35, zorder=1)

    def draw_seg(n_v: np.ndarray, p_v: np.ndarray, col: str, ls: str, lw: float, zorder: int) -> None:
        t = np.array([-n_v[2], n_v[0]], dtype=np.float64)
        norm_t = float(np.linalg.norm(t))
        if norm_t < 1e-6:
            return
        t /= norm_t
        p0 = np.array([p_v[0], p_v[2]], dtype=np.float64)
        a = p0 - 0.28 * t
        b = p0 + 0.28 * t
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, linestyle=ls, linewidth=lw, zorder=zorder)

    for j, inst in enumerate(insts):
        oid = int(inst["obj_id"])
        sup_reg = inst["supervise_reg"] > 0.5
        sup_val = inst["supervise_valid"] > 0.5
        vp_ft = float(preds_ft["vp"][j])

        if sup_reg:
            draw_seg(inst["n_cam_gt"].astype(np.float64), inst["pc_cam_gt"].astype(np.float64), "#00CC00", "-", 2.3, 3)
        draw_seg(preds_sy["n_cam"][j].astype(np.float64), preds_sy["p_c"][j].astype(np.float64), "#FF8C00", "--", 1.3, 4)
        if vp_ft >= 0.5:
            draw_seg(preds_ft["n_cam"][j].astype(np.float64), preds_ft["p_c"][j].astype(np.float64), "#00AAAA", "-", 1.9, 5)
        else:
            draw_seg(preds_ft["n_cam"][j].astype(np.float64), preds_ft["p_c"][j].astype(np.float64), "#EE3333", ":", 1.5, 5)

        if sup_reg or sup_val:
            px, pz = float(preds_ft["p_c"][j][0]), float(preds_ft["p_c"][j][2])
            ax.text(px, pz - 0.06, f"#{oid}", fontsize=5.8, ha="center", color="#222222", zorder=6)

    handles = [
        Line2D([0], [0], color="#00CC00", lw=2.3, label="GT (valid=1)"),
        Line2D([0], [0], color="#FF8C00", lw=1.4, ls="--", label="M1_synth_baseline"),
        Line2D([0], [0], color="#00AAAA", lw=1.9, label="M1_real_ft (pass)"),
        Line2D([0], [0], color="#EE3333", lw=1.6, ls=":", label="M1_real_ft (rej)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7.2, framealpha=0.85)
    ax.set_xlim(float(x_lo - 0.8), float(x_hi + 0.8))
    ax.set_ylim(max(0.2, float(z_lo - 0.55)), float(z_hi + 0.85))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Camera X (m)", fontsize=8.5)
    ax.set_ylabel("Camera Depth Z (m)", fontsize=8.5)
    ax.set_title("Bird's-Eye Top-Down View (Camera X-Z Tangents)", fontsize=9.5)
    ax.grid(True, alpha=0.25)


def build_offline_html(records: List[Dict[str, Any]], eval_comp: Optional[Dict[str, Any]]) -> str:
    summary_cards_html = ""
    if eval_comp:
        rows = []
        for sp_key, label in [
            ("test_daylight", "test_daylight (30f / 306 reg / 402 valid)"),
            ("test_dark99", "test_dark99 (25f / 97 reg)"),
            ("bale_v13_synth_test", "test_synth (70f / 320 reg / 360 valid)"),
        ]:
            sd = eval_comp.get(sp_key, {})
            sy = sd.get("M1_synth_baseline", {})
            ft = sd.get("M1_real_ft", {})
            sy_r, ft_r = sy.get("regression", {}), ft.get("regression", {})
            sy_v, ft_v = sy.get("validity", {}), ft.get("validity", {})
            au_s = f"{sy_v.get('valid_auroc')} → {ft_v.get('valid_auroc')}" if ft_v.get("valid_auroc") is not None else "N/A"
            rows.append(
                f"<div class='card'><div class='ctitle'>{label}</div>"
                f"<div>Normal Mean: <b>{sy_r.get('normal_mean_deg')}° → {ft_r.get('normal_mean_deg')}°</b> "
                f"(P95: {sy_r.get('normal_p95_deg')}° → {ft_r.get('normal_p95_deg')}°)</div>"
                f"<div>Depth MAE: <b>{sy_r.get('depth_mae_mm')} → {ft_r.get('depth_mae_mm')} mm</b> "
                f"| Body P50: {sy_r.get('body_res_p50_med_mm')} → {ft_r.get('body_res_p50_med_mm')} mm</div>"
                f"<div>Valid F1: <b>{sy_v.get('valid_f1_at_0.5')} → {ft_v.get('valid_f1_at_0.5')}</b> "
                f"| AUROC: {au_s} | PassA: {sy_v.get('tier_a_pass_rate')} → {ft_v.get('tier_a_pass_rate')}</div></div>"
            )
        summary_cards_html = "".join(rows)

    records_json = json.dumps(records, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>M1 Real Fine-Tune Test Visualization Gallery (125 Frames)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 18px 24px; background: #10141a; color: #e6edf3; }}
  h1 {{ margin: 0 0 8px 0; font-size: 20px; }}
  .sub {{ color: #9aa6b2; font-size: 13px; margin-bottom: 14px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .card {{ background: #18202a; border: 1px solid #2b3544; border-radius: 8px; padding: 10px 12px; font-size: 12.5px; line-height: 1.55; }}
  .ctitle {{ font-weight: 600; color: #67d4ff; margin-bottom: 4px; }}
  .sheets {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }}
  .sheets a {{ color: #79c0ff; background: #18202a; border: 1px solid #2b3544; padding: 6px 10px; border-radius: 6px; text-decoration: none; font-size: 12.5px; }}
  .sheets a:hover {{ border-color: #67d4ff; }}
  .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; position: sticky; top: 0; background: #10141a; padding: 10px 0; border-bottom: 1px solid #26303d; z-index: 10; }}
  .tab {{ background: #1b2430; color: #c9d1d9; border: 1px solid #2e3949; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  .tab.active {{ background: #1f6feb; border-color: #58a6ff; color: #fff; font-weight: 600; }}
  input, select {{ background: #18202a; color: #e6edf3; border: 1px solid #2e3949; padding: 6px 10px; border-radius: 6px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 12px; }}
  .item {{ background: #161c24; border: 1px solid #27313f; border-radius: 8px; overflow: hidden; cursor: pointer; transition: border-color 0.15s; }}
  .item:hover {{ border-color: #58a6ff; }}
  .item img {{ width: 100%; display: block; background: #0b0e12; }}
  .meta {{ padding: 8px 10px; font-size: 12px; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .tag {{ background: #212b38; padding: 2px 6px; border-radius: 4px; color: #a5d6ff; }}
  .good {{ color: #56d364; font-weight: 600; }}
  .warn {{ color: #e3b341; font-weight: 600; }}
  #modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 100; justify-content: center; align-items: center; flex-direction: column; padding: 20px; }}
  #modal.open {{ display: flex; }}
  #modal img {{ max-width: 96vw; max-height: 86vh; border-radius: 6px; }}
  #mcap {{ margin-top: 10px; font-size: 13px; color: #e6edf3; display: flex; gap: 16px; align-items: center; }}
  #mcap button {{ background: #232d3b; color: #fff; border: 1px solid #3c4b5e; padding: 5px 12px; border-radius: 5px; cursor: pointer; }}
</style>
</head>
<body>
  <h1>M1 Fine-Tuning Held-Out Test Set Visualization (All 125 Frames)</h1>
  <div class="sub">M1_synth_baseline vs M1_real_ft | Splits: test_daylight (30f), test_dark99 (25f), test_synth (70f) | Click any card to inspect full-size (ArrowLeft / ArrowRight / Esc)</div>
  <div class="cards">{summary_cards_html}</div>
  <div class="sheets">
    <a href="compare_test_daylight.png" target="_blank">Cross-Section Contact Sheet: test_daylight</a>
    <a href="compare_test_dark99.png" target="_blank">Cross-Section Contact Sheet: test_dark99</a>
    <a href="eval_comparison.json" target="_blank">eval_comparison.json</a>
    <a href="labeling_audit.json" target="_blank">labeling_audit.json</a>
    <a href="per_frame_metrics.json" target="_blank">per_frame_metrics.json</a>
  </div>
  <div class="toolbar">
    <button class="tab active" data-split="all">ALL (125)</button>
    <button class="tab" data-split="test_daylight">test_daylight (30)</button>
    <button class="tab" data-split="test_dark99">test_dark99 (25)</button>
    <button class="tab" data-split="test_synth">test_synth (70)</button>
    <input id="q" type="text" placeholder="Search stem / episode..." />
    <select id="sort">
      <option value="order">Sort: Frame Order</option>
      <option value="ft_ang_desc">Sort: M1_ft Normal Error ↓</option>
      <option value="imp_desc">Sort: Normal Improvement ↓</option>
      <option value="z_desc">Sort: M1_ft Depth MAE ↓</option>
    </select>
    <span id="cnt" style="font-size:12.5px;color:#8b949e;"></span>
  </div>
  <div id="grid" class="grid"></div>
  <div id="modal">
    <img id="mimg" src="" />
    <div id="mcap">
      <button id="prev">← Prev</button>
      <span id="mtext"></span>
      <button id="next">Next →</button>
      <button id="close">Close (Esc)</button>
    </div>
  </div>
<script>
const FRAMES = {records_json};
let curSplit = "all";
let filtered = [];
let curIdx = 0;

function render() {{
  const q = document.getElementById("q").value.trim().toLowerCase();
  const s = document.getElementById("sort").value;
  filtered = FRAMES.filter(r => {{
    if (curSplit !== "all" && r.split !== curSplit) return false;
    if (q && !(r.stem.toLowerCase().includes(q) || r.episode.toLowerCase().includes(q))) return false;
    return true;
  }});
  if (s === "ft_ang_desc") filtered.sort((a,b) => (b.m1_ft.mean_ang_deg ?? -1) - (a.m1_ft.mean_ang_deg ?? -1));
  else if (s === "imp_desc") filtered.sort((a,b) => ((b.m1_synth.mean_ang_deg ?? 0) - (b.m1_ft.mean_ang_deg ?? 0)) - ((a.m1_synth.mean_ang_deg ?? 0) - (a.m1_ft.mean_ang_deg ?? 0)));
  else if (s === "z_desc") filtered.sort((a,b) => (b.m1_ft.z_mae_mm ?? -1) - (a.m1_ft.z_mae_mm ?? -1));

  document.getElementById("cnt").textContent = `Showing ${{filtered.length}} / ${{FRAMES.length}} frames`;
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  filtered.forEach((r, idx) => {{
    const syA = r.m1_synth.mean_ang_deg !== null ? r.m1_synth.mean_ang_deg.toFixed(2) + "°" : "N/A";
    const ftA = r.m1_ft.mean_ang_deg !== null ? r.m1_ft.mean_ang_deg.toFixed(2) + "°" : "N/A";
    const syZ = r.m1_synth.z_mae_mm !== null ? r.m1_synth.z_mae_mm.toFixed(1) : "N/A";
    const ftZ = r.m1_ft.z_mae_mm !== null ? r.m1_ft.z_mae_mm.toFixed(1) : "N/A";
    const imp = (r.m1_synth.mean_ang_deg !== null && r.m1_ft.mean_ang_deg !== null) ? (r.m1_synth.mean_ang_deg - r.m1_ft.mean_ang_deg) : 0;
    const cls = imp >= 0 ? "good" : "warn";
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `<img loading="lazy" src="${{r.rel_path}}" alt="${{r.stem}}" />
      <div class="meta">
        <span><span class="tag">${{r.split}}</span> <b>${{r.stem}}</b> (${{r.episode}})</span>
        <span class="${{cls}}">${{syA}} → ${{ftA}} | ${{syZ}} → ${{ftZ}}mm | valid=${{r.n_valid1}}/${{r.n_invalid}}/${{r.n_uncertain}}</span>
      </div>`;
    div.onclick = () => openModal(idx);
    grid.appendChild(div);
  }});
}}
function openModal(idx) {{
  curIdx = idx;
  const r = filtered[idx];
  document.getElementById("mimg").src = r.rel_path;
  document.getElementById("mtext").textContent = `${{r.split}} | ${{r.stem}} (${{r.episode}}) | M1_sy→M1_ft ang=${{r.m1_synth.mean_ang_deg}}→${{r.m1_ft.mean_ang_deg}}° zMAE=${{r.m1_synth.z_mae_mm}}→${{r.m1_ft.z_mae_mm}}mm`;
  document.getElementById("modal").classList.add("open");
}}
document.querySelectorAll(".tab").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curSplit = btn.dataset.split;
    render();
  }};
}});
document.getElementById("q").oninput = render;
document.getElementById("sort").onchange = render;
document.getElementById("close").onclick = () => document.getElementById("modal").classList.remove("open");
document.getElementById("prev").onclick = (e) => {{ e.stopPropagation(); if (filtered.length) openModal((curIdx - 1 + filtered.length) % filtered.length); }};
document.getElementById("next").onclick = (e) => {{ e.stopPropagation(); if (filtered.length) openModal((curIdx + 1) % filtered.length); }};
document.getElementById("modal").onclick = (e) => {{ if (e.target.id === "modal") document.getElementById("modal").classList.remove("open"); }};
document.addEventListener("keydown", (e) => {{
  if (!document.getElementById("modal").classList.contains("open")) return;
  if (e.key === "Escape") document.getElementById("modal").classList.remove("open");
  if (e.key === "ArrowLeft") openModal((curIdx - 1 + filtered.length) % filtered.length);
  if (e.key === "ArrowRight") openModal((curIdx + 1) % filtered.length);
}});
render();
</script>
</body>
</html>
"""


@torch.no_grad()
def main() -> None:
    os.makedirs(OUT_VIS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_sy = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device).eval()
    m_sy.load_state_dict(torch.load(CKPT_SYNTH, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    m_ft = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device).eval()
    m_ft.load_state_dict(torch.load(CKPT_FT, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    with open(os.path.join(CURATED_DIR, "splits.json")) as f:
        ep_map = json.load(f).get("episode_map", {})

    split_configs = [
        ("test_daylight", CuratedBaleDataset(CURATED_DIR, split="test_daylight", augment=False, is_real=True)),
        ("test_dark99", CuratedBaleDataset(CURATED_DIR, split="test_dark99", augment=False, is_real=True)),
        ("test_synth", CuratedBaleDataset(SYNTH_DIR, split="test", augment=False, is_real=False)),
    ]

    all_records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    for split_name, ds in split_configs:
        sub_dir = os.path.join(OUT_VIS_DIR, split_name)
        os.makedirs(sub_dir, exist_ok=True)
        counts[split_name] = 0

        for idx in range(len(ds)):
            item = ds[idx]
            stem = item["stem"]
            insts = item["instances"]
            ep_name = ep_map.get(stem, "bale_v13_synth" if split_name == "test_synth" else "unknown")

            img_path = os.path.join(ds.data_dir, "images", f"{stem}{ds.img_ext}")
            msk_path = os.path.join(ds.data_dir, "masks", f"{stem}_inst.png")
            img_bgr = cv2.resize(cv2.imread(img_path, cv2.IMREAD_COLOR), (ds.W, ds.H), interpolation=cv2.INTER_LINEAR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            is_dark = float(img_rgb.mean()) < 40.0
            if is_dark:
                img_disp = np.clip((img_rgb.astype(np.float32) / 255.0) ** (1.0 / 2.2) * 2.5, 0.0, 1.0)
            else:
                img_disp = img_rgb.astype(np.float32) / 255.0

            inst_mask = cv2.resize(
                cv2.imread(msk_path, cv2.IMREAD_UNCHANGED),
                (ds.W, ds.H),
                interpolation=cv2.INTER_NEAREST,
            )
            canvas = build_base_canvas(img_disp, inst_mask, insts)

            if len(insts) > 0:
                b_cpu = collate_curated_batch([item])
                b_dev = {k: (v.to(device) if k in TENSOR_KEYS and torch.is_tensor(v) else v) for k, v in b_cpu.items()}
                o_sy = m_sy(b_dev, return_aux=False)
                o_ft = m_ft(b_dev, return_aux=False)
                preds_sy = {
                    "n_cam": o_sy["n_cam"].cpu().numpy(),
                    "z_c": o_sy["z_c"].cpu().numpy(),
                    "p_c": o_sy["p_c"].cpu().numpy(),
                    "vp": torch.sigmoid(o_sy["valid_logit"]).cpu().numpy(),
                }
                preds_ft = {
                    "n_cam": o_ft["n_cam"].cpu().numpy(),
                    "z_c": o_ft["z_c"].cpu().numpy(),
                    "p_c": o_ft["p_c"].cpu().numpy(),
                    "vp": torch.sigmoid(o_ft["valid_logit"]).cpu().numpy(),
                }
            else:
                empty_arr = {
                    "n_cam": np.zeros((0, 3)),
                    "z_c": np.zeros((0,)),
                    "p_c": np.zeros((0, 3)),
                    "vp": np.zeros((0,)),
                }
                preds_sy = empty_arr
                preds_ft = empty_arr

            fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.8))
            st_sy = draw_model_panel(axes[0, 0], canvas, ds.K, ds.W, ds.H, insts, preds_sy, "#FF9500", "M1_synth_baseline")
            st_ft = draw_model_panel(axes[0, 1], canvas, ds.K, ds.W, ds.H, insts, preds_ft, "#00F0FF", "M1_real_ft")
            med_res_mm = draw_residual_panel(axes[1, 0], fig, img_disp, ds.K, ds.W, ds.H, insts, preds_ft)
            draw_bev_panel(axes[1, 1], insts, preds_sy, preds_ft)

            n_v1 = sum(1 for x in insts if x["supervise_reg"] > 0.5)
            n_inv = sum(1 for x in insts if x["supervise_valid"] > 0.5 and x["supervise_reg"] <= 0.5)
            n_unc = len(insts) - n_v1 - n_inv
            dark_tag = " [gamma-lifted]" if is_dark else ""
            sy_a = f"{st_sy['mean_ang_deg']:.2f}°" if st_sy["mean_ang_deg"] is not None else "N/A"
            ft_a = f"{st_ft['mean_ang_deg']:.2f}°" if st_ft["mean_ang_deg"] is not None else "N/A"
            sy_z = f"{st_sy['z_mae_mm']:.1f}mm" if st_sy["z_mae_mm"] is not None else "N/A"
            ft_z = f"{st_ft['z_mae_mm']:.1f}mm" if st_ft["z_mae_mm"] is not None else "N/A"

            fig.suptitle(
                f"{split_name} | {stem} (ep={ep_name}){dark_tag} | valid1={n_v1}, invalid={n_inv}, uncertain={n_unc} | "
                f"M1_sy→M1_ft: ang {sy_a}→{ft_a}, zMAE {sy_z}→{ft_z}",
                fontsize=11.0,
                fontweight="bold",
                y=0.992,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.972])
            rel_path = f"{split_name}/{stem}.png"
            out_png = os.path.join(OUT_VIS_DIR, rel_path)
            plt.savefig(out_png, dpi=120)
            plt.close(fig)

            all_records.append({
                "split": split_name,
                "stem": stem,
                "episode": ep_name,
                "rel_path": rel_path,
                "n_instances": len(insts),
                "n_valid1": n_v1,
                "n_invalid": n_inv,
                "n_uncertain": n_unc,
                "m1_synth": st_sy,
                "m1_ft": st_ft,
                "ft_body_med_res_mm": med_res_mm,
            })
            counts[split_name] += 1

        print(f"Rendered {split_name}: {counts[split_name]} frames", flush=True)

    # Copy companion summary plots and JSON reports into test_vis/
    for src_rel, dst_name in [
        ("results_real_ft/plots/compare_test_daylight.png", "compare_test_daylight.png"),
        ("results_real_ft/plots/compare_test_dark99.png", "compare_test_dark99.png"),
        ("results_real_ft/eval_comparison.json", "eval_comparison.json"),
        ("results_real_ft/labeling_audit.json", "labeling_audit.json"),
        ("checkpoints_real_ft/M1_real_ft_history.json", "M1_real_ft_history.json"),
    ]:
        src_p = os.path.join(PROJECT_ROOT, src_rel)
        if os.path.isfile(src_p):
            shutil.copy2(src_p, os.path.join(OUT_VIS_DIR, dst_name))

    with open(os.path.join(OUT_VIS_DIR, "per_frame_metrics.json"), "w") as f:
        json.dump({"counts": counts, "total": sum(counts.values()), "frames": all_records}, f, indent=2)

    eval_comp = None
    eval_json_p = os.path.join(OUT_VIS_DIR, "eval_comparison.json")
    if os.path.isfile(eval_json_p):
        with open(eval_json_p) as f:
            eval_comp = json.load(f)

    html = build_offline_html(all_records, eval_comp)
    with open(os.path.join(OUT_VIS_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    print(f"DONE: total={sum(counts.values())} frames rendered into {OUT_VIS_DIR}")


if __name__ == "__main__":
    main()
