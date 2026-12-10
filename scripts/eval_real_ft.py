#!/usr/bin/env python3
"""Comprehensive 4-way evaluation, dual-stage ONNX export/benchmark, and qualitative comparison."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.dataset import BaleFrameDataset, IMAGENET_MEAN, IMAGENET_STD, collate_frame_batch
from src.geometry import (
    compute_edt_anchor,
    frustum_rotation_from_ray,
    normal_orient_toward_cam,
    pinhole_ray,
    transform_plane,
)
from src.models.plan2_models import FrustumDenseFusionPlaneNet, InstancePlaneHeadOnnxWrapper
from src.models.ransac_baselines import ransac_3d_plane
from src.real_dataset import CuratedBaleDataset, collate_curated_batch

REAL_99_DIR = "/home/yunyi/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003"
CURATED_DIR = os.path.join(PROJECT_ROOT, "data/real_v13_curated")
SYNTH_DIR = os.path.join(PROJECT_ROOT, "data/bale_v13_synth")
OUT_DIR = os.path.join(PROJECT_ROOT, "results_real_ft")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
CKPT_SYNTH = os.path.join(PROJECT_ROOT, "checkpoints/M1_best.pt")
CKPT_FT = os.path.join(PROJECT_ROOT, "checkpoints_real_ft/M1_real_ft_best.pt")
ONNX_DIR = os.path.join(PROJECT_ROOT, "checkpoints_real_ft")


def make_transform(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [x, y, z]
    return T


def build_c4_to_base() -> np.ndarray:
    t_ppc_to_veh = make_transform(-0.97, 0.0, 2.525, 0.019, 0.01, -0.02)
    t_cpc4_to_ppc = make_transform(1.46, 0.05, -1.5, -1.55, -0.545, -1.565)
    return t_ppc_to_veh @ t_cpc4_to_ppc


def run_zcm_vertical(
    pts_cam: np.ndarray,
    K: np.ndarray,
    W: int,
    H: int,
    edt_map: np.ndarray,
    r_c: np.ndarray,
    T_cam_to_base: np.ndarray,
    T_base_to_cam: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Replicate cotton_segmentation.cpp 2D base_link vertical line RANSAC + 18% EDT erosion."""
    if len(pts_cam) == 0:
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, 3.5, 3.5 * r_c, 0.0

    z_med_all = float(np.median(pts_cam[:, 2]))
    u = K[0, 0] * (pts_cam[:, 0] / np.maximum(pts_cam[:, 2], 1e-4)) + K[0, 2]
    v = K[1, 1] * (pts_cam[:, 1] / np.maximum(pts_cam[:, 2], 1e-4)) + K[1, 2]
    ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
    vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
    edts = edt_map[vi, ui]
    max_edt = float(edt_map.max()) if edt_map.size > 0 else 0.0
    pts_eroded = pts_cam[edts >= 0.18 * max_edt] if max_edt > 0 else pts_cam

    if len(pts_eroded) < 5:
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, z_med_all, z_med_all * r_c, 0.0

    pts_base = (T_cam_to_base[:3, :3] @ pts_eroded.T).T + T_cam_to_base[:3, 3]
    xy = pts_base[:, :2]
    n_pts = len(xy)
    rng = np.random.default_rng(seed)

    best_cnt = -1
    best_sq = float("inf")
    best_inliers = None
    tol = 0.03
    for _ in range(200):
        idx = rng.choice(n_pts, size=2, replace=False)
        p0, p1 = xy[idx[0]], xy[idx[1]]
        d = p1 - p0
        norm = float(np.linalg.norm(d))
        if norm < 1e-6:
            continue
        n2 = np.array([-d[1], d[0]], dtype=np.float64) / norm
        dist = np.abs((xy - p0[None, :]) @ n2)
        inliers = dist < tol
        cnt = int(np.sum(inliers))
        sq = float(np.sum(dist[inliers] ** 2)) if cnt > 0 else float("inf")
        if cnt > best_cnt or (cnt == best_cnt and sq < best_sq):
            best_cnt = cnt
            best_sq = sq
            best_inliers = inliers

    if best_inliers is None or best_cnt < 4:
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, z_med_all, z_med_all * r_c, 0.0

    in_xy = xy[best_inliers]
    mu_xy = in_xy.mean(axis=0)
    _, _, vh = np.linalg.svd(in_xy - mu_xy, full_matrices=False)
    n2_fit = vh[-1]
    n_base = np.array([n2_fit[0], n2_fit[1], 0.0], dtype=np.float64)
    n_base /= (np.linalg.norm(n_base) + 1e-12)
    mu_base = np.array([mu_xy[0], mu_xy[1], float(np.mean(pts_base[best_inliers, 2]))], dtype=np.float64)

    cam_orig_base = T_cam_to_base[:3, 3]
    if float(np.dot(n_base, cam_orig_base - mu_base)) < 0.0:
        n_base = -n_base

    dists_base = np.abs((pts_base - mu_base[None, :]) @ n_base)
    inlier_ratio = float(np.mean(dists_base < tol))
    p90_res = float(np.percentile(dists_base, 90))

    n_cam, p0_cam = transform_plane(n_base, mu_base, T_base_to_cam)
    n_cam = normal_orient_toward_cam(n_cam)

    den = float(np.dot(n_cam, r_c))
    if abs(den) < 0.15:
        z_c = z_med_all
    else:
        z_c = float(np.dot(n_cam, p0_cam) / den)
    depth_ok = 0.25 < z_c < 15.0
    if not depth_ok:
        z_c = z_med_all
    p_c = z_c * r_c

    is_valid = depth_ok and (inlier_ratio >= 0.55) and (p90_res <= 0.15) and (len(pts_eroded) >= 5)
    if is_valid:
        valid_prob = float(np.clip(0.5 + 0.5 * inlier_ratio, 0.5, 1.0))
    else:
        valid_prob = float(np.clip(0.45 * min(inlier_ratio / 0.55, 0.15 / max(p90_res, 1e-4)), 0.0, 0.49))
    return n_cam, z_c, p_c, valid_prob


def summarize_records(records: List[Dict[str, Any]], include_valid_metrics: bool = True) -> Dict[str, Any]:
    reg_recs = [r for r in records if r["supervise_reg"]]
    val_recs = [r for r in records if r["supervise_valid"]]

    summary: Dict[str, Any] = {
        "n_total": len(records),
        "n_valid1_reg": len(reg_recs),
        "n_valid_sup": len(val_recs),
    }

    if reg_recs:
        ang = np.array([r["ang_deg"] for r in reg_recs], dtype=np.float64)
        dep = np.array([r["depth_mm"] for r in reg_recs], dtype=np.float64)
        body_p50_list = [r["body_res_p50_mm"] for r in reg_recs if r["body_res_p50_mm"] is not None]
        body_p95_list = [r["body_res_p95_mm"] for r in reg_recs if r["body_res_p95_mm"] is not None]
        body_in3_list = [r["body_in3cm"] for r in reg_recs if r["body_in3cm"] is not None]
        summary["regression"] = {
            "normal_mean_deg": round(float(np.mean(ang)), 3),
            "normal_p50_deg": round(float(np.median(ang)), 3),
            "normal_p95_deg": round(float(np.percentile(ang, 95)), 3),
            "normal_lt3deg_pct": round(float(np.mean(ang < 3.0) * 100.0), 2),
            "normal_lt5deg_pct": round(float(np.mean(ang < 5.0) * 100.0), 2),
            "normal_lt10deg_pct": round(float(np.mean(ang < 10.0) * 100.0), 2),
            "depth_mae_mm": round(float(np.mean(dep)), 2),
            "depth_p50_mm": round(float(np.median(dep)), 2),
            "depth_p95_mm": round(float(np.percentile(dep, 95)), 2),
            "depth_lt20mm_pct": round(float(np.mean(dep < 20.0) * 100.0), 2),
            "depth_lt30mm_pct": round(float(np.mean(dep < 30.0) * 100.0), 2),
            "depth_lt50mm_pct": round(float(np.mean(dep < 50.0) * 100.0), 2),
            "body_res_p50_med_mm": round(float(np.median(body_p50_list)), 2) if body_p50_list else None,
            "body_res_p95_med_mm": round(float(np.median(body_p95_list)), 2) if body_p95_list else None,
            "body_in3cm_mean_pct": round(float(np.mean(body_in3_list) * 100.0), 2) if body_in3_list else None,
        }
    else:
        summary["regression"] = None

    if include_valid_metrics and val_recs:
        y_true = np.array([int(r["valid_gt"] > 0.5) for r in val_recs], dtype=np.int64)
        y_prob = np.array([r["valid_prob"] for r in val_recs], dtype=np.float64)
        y_pred = (y_prob >= 0.5).astype(np.int64)
        has_both = len(np.unique(y_true)) == 2
        tier_a = y_true == 1
        tier_b = y_true == 0
        summary["validity"] = {
            "valid_auroc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else None,
            "valid_f1_at_0.5": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "tier_a_pass_rate": round(float(np.mean(y_pred[tier_a])), 4) if np.any(tier_a) else None,
            "tier_b_fp_rate": round(float(np.mean(y_pred[tier_b])), 4) if np.any(tier_b) else None,
            "all_pass_rate": round(float(np.mean([1 if r["valid_prob"] >= 0.5 else 0 for r in records])), 4),
        }
    else:
        summary["validity"] = {
            "valid_auroc": None,
            "valid_f1_at_0.5": None,
            "tier_a_pass_rate": None,
            "tier_b_fp_rate": None,
            "all_pass_rate": round(float(np.mean([1 if r["valid_prob"] >= 0.5 else 0 for r in records])), 4) if records else None,
        }

    # Condition breakdown on valid=1
    conds = sorted({r["condition"] for r in reg_recs})
    by_cond: Dict[str, Any] = {}
    for c in conds:
        sub = [r for r in reg_recs if r["condition"] == c]
        ang = np.array([r["ang_deg"] for r in sub], dtype=np.float64)
        dep = np.array([r["depth_mm"] for r in sub], dtype=np.float64)
        bp = [r["body_res_p50_mm"] for r in sub if r["body_res_p50_mm"] is not None]
        vp = [1 if r["valid_prob"] >= 0.5 else 0 for r in sub]
        by_cond[c] = {
            "n": len(sub),
            "normal_mean_deg": round(float(np.mean(ang)), 3),
            "normal_p50_deg": round(float(np.median(ang)), 3),
            "normal_p95_deg": round(float(np.percentile(ang, 95)), 3),
            "depth_mae_mm": round(float(np.mean(dep)), 2),
            "body_res_p50_med_mm": round(float(np.median(bp)), 2) if bp else None,
            "pass_rate": round(float(np.mean(vp)), 4),
        }
    summary["by_condition_valid1"] = by_cond
    return summary


@torch.no_grad()
def evaluate_dataset(
    ds: CuratedBaleDataset,
    models: Dict[str, torch.nn.Module],
    device: torch.device,
    T_cam_to_base: Optional[np.ndarray],
    T_base_to_cam: Optional[np.ndarray],
    eval_zcm: bool = True,
    eval_ransac: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]]:
    """Run all requested methods on ds, returning summaries + per-instance prediction dict."""
    records_by_method: Dict[str, List[Dict[str, Any]]] = {k: [] for k in models.keys()}
    preds_map: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {k: {} for k in models.keys()}
    if eval_ransac:
        records_by_method["RANSAC-3D"] = []
        preds_map["RANSAC-3D"] = {}
    if eval_zcm:
        records_by_method["ZCM-Vertical"] = []
        preds_map["ZCM-Vertical"] = {}

    tensor_keys = [
        "images", "img_idx", "anchor_2d", "r_c", "R_frustum", "z_init",
        "pt_feat", "pt_uv_grid", "pt_valid", "pt_cam_sample", "aux_lbl",
        "roi_grid", "roi_mask", "n_cam_gt", "z_c_gt", "pc_cam_gt", "valid_gt",
    ]

    for f_idx in range(len(ds)):
        item = ds[f_idx]
        if len(item["instances"]) == 0:
            continue
        stem = item["stem"]
        batch_cpu = collate_curated_batch([item])
        batch_dev = dict(batch_cpu)
        for k in tensor_keys:
            if k in batch_dev and torch.is_tensor(batch_dev[k]):
                batch_dev[k] = batch_dev[k].to(device)

        # Load EDT map once per frame only when needed by ZCM-Vertical
        inst_mask_640 = None
        if eval_zcm:
            msk_path = os.path.join(ds.data_dir, "masks", f"{stem}_inst.png")
            inst_mask_orig = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
            inst_mask_640 = cv2.resize(inst_mask_orig, (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)

        # Neural forward passes
        neural_outs: Dict[str, Dict[str, np.ndarray]] = {}
        for mname, mdl in models.items():
            out = mdl(batch_dev, return_aux=False)
            neural_outs[mname] = {
                "n_cam": out["n_cam"].cpu().numpy(),
                "z_c": out["z_c"].cpu().numpy(),
                "p_c": out["p_c"].cpu().numpy(),
                "vp": torch.sigmoid(out["valid_logit"]).cpu().numpy(),
            }

        n_inst = len(batch_cpu["obj_ids"])
        for b in range(n_inst):
            oid = int(batch_cpu["obj_ids"][b])
            cond = batch_cpu["conditions"][b]
            tier = batch_cpu["label_tiers"][b]
            sup_reg = bool(float(batch_cpu["supervise_reg"][b]) > 0.5)
            sup_val = bool(float(batch_cpu["supervise_valid"][b]) > 0.5)
            valid_gt = float(batch_cpu["valid_gt"][b])
            n_gt = batch_cpu["n_cam_gt"][b].numpy().astype(np.float64)
            z_gt = float(batch_cpu["z_c_gt"][b])
            rc = batch_cpu["r_c"][b].numpy().astype(np.float64)
            pts_raw = batch_cpu["raw_pts_cam_list"][b].astype(np.float64)

            aux_l = batch_cpu["aux_lbl"][b].numpy()
            pt_val = batch_cpu["pt_valid"][b].numpy() > 0.5
            pts_samp = batch_cpu["pt_cam_sample"][b].numpy().astype(np.float64)
            body_pts = pts_samp[(aux_l == 2) & pt_val]

            def record_pred(method_name: str, n_p: np.ndarray, z_p: float, p_p: np.ndarray, vp: float) -> None:
                n_p = n_p / (np.linalg.norm(n_p) + 1e-12)
                if n_p[2] > 0:
                    n_p = -n_p
                ang = float(np.degrees(np.arccos(np.clip(np.dot(n_p, n_gt), -1.0, 1.0))))
                d_mm = abs(float(z_p) - z_gt) * 1000.0
                if len(body_pts) > 0:
                    b_res = np.abs((body_pts - p_p[None, :]) @ n_p)
                    b_p50 = float(np.median(b_res) * 1000.0)
                    b_p95 = float(np.percentile(b_res, 95) * 1000.0)
                    b_in3 = float(np.mean(b_res < 0.03))
                else:
                    b_p50, b_p95, b_in3 = None, None, None
                rec = {
                    "stem": stem,
                    "obj_id": oid,
                    "condition": cond,
                    "label_tier": tier,
                    "supervise_reg": sup_reg,
                    "supervise_valid": sup_val,
                    "valid_gt": valid_gt,
                    "ang_deg": ang,
                    "depth_mm": d_mm,
                    "body_res_p50_mm": b_p50,
                    "body_res_p95_mm": b_p95,
                    "body_in3cm": b_in3,
                    "valid_prob": float(vp),
                }
                records_by_method[method_name].append(rec)
                preds_map[method_name][(stem, oid)] = {
                    "n_cam": n_p.astype(np.float64),
                    "z_c": float(z_p),
                    "p_c": p_p.astype(np.float64),
                    "valid_prob": float(vp),
                    "ang_deg": ang,
                    "depth_mm": d_mm,
                }

            for mname in models:
                record_pred(
                    mname,
                    neural_outs[mname]["n_cam"][b].astype(np.float64),
                    float(neural_outs[mname]["z_c"][b]),
                    neural_outs[mname]["p_c"][b].astype(np.float64),
                    float(neural_outs[mname]["vp"][b]),
                )

            if eval_ransac:
                n_r, z_r, p_r, vp_r = ransac_3d_plane(pts_raw, rc, seed=100 + f_idx * 50 + oid)
                record_pred("RANSAC-3D", n_r, z_r, p_r, vp_r)

            if eval_zcm and inst_mask_640 is not None and T_cam_to_base is not None:
                _, _, edt_map = compute_edt_anchor(inst_mask_640 == (oid + 1))
                n_z, z_z, p_z, vp_z = run_zcm_vertical(
                    pts_raw, ds.K, ds.W, ds.H, edt_map, rc, T_cam_to_base, T_base_to_cam,
                    seed=100 + f_idx * 50 + oid,
                )
                record_pred("ZCM-Vertical", n_z, z_z, p_z, vp_z)

    summaries = {m: summarize_records(recs, include_valid_metrics=True) for m, recs in records_by_method.items()}
    return summaries, preds_map


@torch.no_grad()
def evaluate_full_99_audit(
    models: Dict[str, torch.nn.Module],
    device: torch.device,
    T_cam_to_base: np.ndarray,
    T_base_to_cam: np.ndarray,
) -> Dict[str, Any]:
    """Audit pass rate and raw point-to-plane residual across all 99 frames of old dark episode."""
    ds99 = BaleFrameDataset(REAL_99_DIR, augment=False)
    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"vp": [], "res_mm": [], "in3": []} for m in list(models.keys()) + ["RANSAC-3D", "ZCM-Vertical"]
    }
    tensor_keys = [
        "images", "img_idx", "anchor_2d", "r_c", "R_frustum", "z_init",
        "pt_feat", "pt_uv_grid", "pt_valid", "pt_cam_sample", "roi_grid", "roi_mask",
    ]
    n_total_inst = 0

    for f_idx in range(len(ds99)):
        item = ds99[f_idx]
        if len(item["instances"]) == 0:
            continue
        stem = item["stem"]
        batch_cpu = collate_frame_batch([item])
        batch_dev = {k: (v.to(device) if k in tensor_keys and torch.is_tensor(v) else v) for k, v in batch_cpu.items()}

        msk_path = os.path.join(REAL_99_DIR, "masks", f"{stem}_inst.png")
        inst_mask_640 = cv2.resize(cv2.imread(msk_path, cv2.IMREAD_UNCHANGED), (ds99.W, ds99.H), interpolation=cv2.INTER_NEAREST)

        neural_outs = {}
        for mname, mdl in models.items():
            out = mdl(batch_dev, return_aux=False)
            neural_outs[mname] = (
                out["n_cam"].cpu().numpy(),
                out["p_c"].cpu().numpy(),
                torch.sigmoid(out["valid_logit"]).cpu().numpy(),
            )

        for b in range(len(batch_cpu["obj_ids"])):
            n_total_inst += 1
            oid = int(batch_cpu["obj_ids"][b])
            pts = batch_cpu["raw_pts_cam_list"][b].astype(np.float64)
            rc = batch_cpu["r_c"][b].numpy().astype(np.float64)

            def add_stat(mname: str, n_p: np.ndarray, p_p: np.ndarray, vp: float) -> None:
                stats[mname]["vp"].append(float(vp))
                if len(pts) > 0:
                    res = np.abs((pts - p_p[None, :]) @ (n_p / (np.linalg.norm(n_p) + 1e-12)))
                    stats[mname]["res_mm"].append(float(np.median(res) * 1000.0))
                    stats[mname]["in3"].append(float(np.mean(res < 0.03)))

            for mname in models:
                n_arr, p_arr, vp_arr = neural_outs[mname]
                add_stat(mname, n_arr[b].astype(np.float64), p_arr[b].astype(np.float64), float(vp_arr[b]))

            n_r, _, p_r, vp_r = ransac_3d_plane(pts, rc, seed=200 + f_idx * 50 + oid)
            add_stat("RANSAC-3D", n_r, p_r, vp_r)

            _, _, edt_map = compute_edt_anchor(inst_mask_640 == (oid + 1))
            n_z, _, p_z, vp_z = run_zcm_vertical(
                pts, ds99.K, ds99.W, ds99.H, edt_map, rc, T_cam_to_base, T_base_to_cam,
                seed=200 + f_idx * 50 + oid,
            )
            add_stat("ZCM-Vertical", n_z, p_z, vp_z)

    summary = {"n_frames": len(ds99), "n_instances": n_total_inst, "methods": {}}
    for mname, d in stats.items():
        vp = np.array(d["vp"], dtype=np.float64)
        res = np.array(d["res_mm"], dtype=np.float64)
        in3 = np.array(d["in3"], dtype=np.float64)
        summary["methods"][mname] = {
            "pass_rate_at_0.5": round(float(np.mean(vp >= 0.5)), 4),
            "mean_valid_prob": round(float(np.mean(vp)), 4),
            "raw_pts_med_res_mm": round(float(np.median(res)), 2) if len(res) else None,
            "raw_pts_in3cm_pct": round(float(np.mean(in3) * 100.0), 2) if len(in3) else None,
        }
    return summary


def get_onnx_ops(onnx_path: str) -> List[str]:
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    return sorted({n.op_type for n in model.graph.node})


def bench_torch(fn, runs_warmup: int = 100, runs_timed: int = 200) -> float:
    with torch.no_grad():
        for _ in range(runs_warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs_timed):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / runs_timed


def bench_ort(sess: ort.InferenceSession, feed: Dict[str, np.ndarray], runs_warmup: int = 100, runs_timed: int = 200) -> float:
    for _ in range(runs_warmup):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs_timed):
        sess.run(None, feed)
    return (time.perf_counter() - t0) * 1000.0 / runs_timed


def export_and_benchmark_onnx(model_ft: FrustumDenseFusionPlaneNet, sample_ds: CuratedBaleDataset, device: torch.device) -> Dict[str, Any]:
    os.makedirs(ONNX_DIR, exist_ok=True)
    enc_onnx = os.path.join(ONNX_DIR, "m1_real_ft_image_encoder.onnx")
    head_onnx = os.path.join(ONNX_DIR, "m1_real_ft_instance_head.onnx")

    model_ft.eval()
    img_enc = model_ft.img_backbone.eval()
    inst_wrap = InstancePlaneHeadOnnxWrapper(model_ft.inst_head).eval()

    total_params = sum(p.numel() for p in model_ft.parameters())
    aux_params = sum(p.numel() for p in model_ft.inst_head.aux_head.parameters())
    infer_params = total_params - aux_params

    loader = DataLoader(sample_ds, batch_size=2, shuffle=False, collate_fn=collate_curated_batch)
    real_batch = next(iter(loader))
    real_img = real_batch["images"][:1].to(device)

    torch.onnx.export(
        img_enc, (real_img,), enc_onnx,
        opset_version=17, dynamo=False,
        input_names=["image"], output_names=["feat_map"],
    )
    enc_ops = get_onnx_ops(enc_onnx)

    B_dummy = 4
    with torch.no_grad():
        dummy_feat = img_enc(real_img)
    in_names = ["feat_map", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"]
    out_names = ["n_cam", "z_c", "p_c", "valid_logit"]
    dyn_axes = {k: {0: "batch_inst"} for k in in_names[1:] + out_names}
    dummy_inputs = (
        dummy_feat,
        real_batch["pt_feat"][:B_dummy].to(device),
        real_batch["pt_uv_grid"][:B_dummy].to(device),
        real_batch["pt_valid"][:B_dummy].to(device),
        real_batch["roi_grid"][:B_dummy].to(device),
        real_batch["roi_mask"][:B_dummy].to(device),
        real_batch["R_frustum"][:B_dummy].to(device),
        real_batch["r_c"][:B_dummy].to(device),
        real_batch["z_init"][:B_dummy].to(device),
    )
    torch.onnx.export(
        inst_wrap, dummy_inputs, head_onnx,
        opset_version=17, dynamo=False,
        input_names=in_names, output_names=out_names, dynamic_axes=dyn_axes,
    )
    head_ops = get_onnx_ops(head_onnx)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    enc_sess = ort.InferenceSession(enc_onnx, providers=providers)
    head_sess = ort.InferenceSession(head_onnx, providers=providers)

    n_avail = len(real_batch["z_init"])
    rep = (16 + n_avail - 1) // n_avail

    def get_slice(key: str, B: int) -> torch.Tensor:
        t = real_batch[key]
        tiled = t.repeat((rep,) + (1,) * (t.ndim - 1))
        return tiled[:B].to(device)

    # Exact FP32 parity check in an isolated CUDA child with NVIDIA_TF32_OVERRIDE=0
    # (disables TF32 inside cuDNN/CUDAExecutionProvider as well as PyTorch)
    tmp_npz = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    tmp_npz_path = tmp_npz.name
    tmp_npz.close()
    try:
        np.savez(
            tmp_npz_path,
            image=real_img.cpu().numpy(),
            pt_feat=get_slice("pt_feat", 16).cpu().numpy(),
            pt_uv_grid=get_slice("pt_uv_grid", 16).cpu().numpy(),
            pt_valid=get_slice("pt_valid", 16).cpu().numpy(),
            roi_grid=get_slice("roi_grid", 16).cpu().numpy(),
            roi_mask=get_slice("roi_mask", 16).cpu().numpy(),
            R_frustum=get_slice("R_frustum", 16).cpu().numpy(),
            r_c=get_slice("r_c", 16).cpu().numpy(),
            z_init=get_slice("z_init", 16).cpu().numpy(),
        )
        parity_script = f"""
import os, sys, json, numpy as np
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, onnxruntime as ort
sys.path.insert(0, {PROJECT_ROOT!r})
from src.models.plan2_models import FrustumDenseFusionPlaneNet, InstancePlaneHeadOnnxWrapper
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
mdl = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(dev)
mdl.load_state_dict(torch.load({CKPT_FT!r}, map_location="cpu", weights_only=False)["state_dict"], strict=True)
mdl.eval()
enc = mdl.img_backbone.eval()
head = InstancePlaneHeadOnnxWrapper(mdl.inst_head).eval()
es = ort.InferenceSession({enc_onnx!r}, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
hs = ort.InferenceSession({head_onnx!r}, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
z = np.load({tmp_npz_path!r})
img_t = torch.from_numpy(z["image"]).to(dev)
with torch.no_grad():
    fm_t = enc(img_t)
    fm_np = fm_t.cpu().numpy()
ort_fm = es.run(None, {{"image": z["image"]}})[0]
enc_diff = float(np.max(np.abs(fm_np - ort_fm)))
assert enc_diff <= 2e-4, f"Encoder ONNX parity exceeded 2e-4: {{enc_diff}}"
by_b = {{}}
out_names = ["n_cam", "z_c", "p_c", "valid_logit"]
for B in [1, 4, 8, 16]:
    pt_f = torch.from_numpy(z["pt_feat"][:B]).to(dev)
    uv_g = torch.from_numpy(z["pt_uv_grid"][:B]).to(dev)
    pt_v = torch.from_numpy(z["pt_valid"][:B]).to(dev)
    rg = torch.from_numpy(z["roi_grid"][:B]).to(dev)
    rm = torch.from_numpy(z["roi_mask"][:B]).to(dev)
    R_fr = torch.from_numpy(z["R_frustum"][:B]).to(dev)
    rc = torch.from_numpy(z["r_c"][:B]).to(dev)
    zi = torch.from_numpy(z["z_init"][:B]).to(dev)
    with torch.no_grad():
        po = head(fm_t, pt_f, uv_g, pt_v, rg, rm, R_fr, rc, zi)
    feed = {{
        "feat_map": fm_np,
        "pt_feat": z["pt_feat"][:B], "pt_uv_grid": z["pt_uv_grid"][:B],
        "pt_valid": z["pt_valid"][:B], "roi_grid": z["roi_grid"][:B],
        "roi_mask": z["roi_mask"][:B], "R_frustum": z["R_frustum"][:B],
        "r_c": z["r_c"][:B], "z_init": z["z_init"][:B],
    }}
    oo = hs.run(None, feed)
    diffs = {{n: float(np.max(np.abs(p.cpu().numpy() - o))) for n, p, o in zip(out_names, po, oo)}}
    vp_pt = 1.0 / (1.0 + np.exp(-po[3].cpu().numpy()))
    vp_ort = 1.0 / (1.0 + np.exp(-oo[3]))
    diffs["valid_prob"] = float(np.max(np.abs(vp_pt - vp_ort)))
    for kd, vd in diffs.items():
        assert vd <= 2e-4, f"Head ONNX parity B={{B}} {{kd}}={{vd}} > 2e-4"
    by_b[str(B)] = {{k: round(v, 7) for k, v in diffs.items()}}
# Verify zero-point safety in exported ONNX graph too
zpt_v = np.zeros_like(z["pt_valid"][:1])
zpt_f = np.zeros_like(z["pt_feat"][:1])
with torch.no_grad():
    z_po = head(fm_t, torch.from_numpy(zpt_f).to(dev), torch.from_numpy(z["pt_uv_grid"][:1]).to(dev),
                torch.from_numpy(zpt_v).to(dev), torch.from_numpy(z["roi_grid"][:1]).to(dev),
                torch.from_numpy(z["roi_mask"][:1]).to(dev), torch.from_numpy(z["R_frustum"][:1]).to(dev),
                torch.from_numpy(z["r_c"][:1]).to(dev), torch.from_numpy(z["z_init"][:1]).to(dev))
z_oo = hs.run(None, {{
    "feat_map": fm_np, "pt_feat": zpt_f, "pt_uv_grid": z["pt_uv_grid"][:1], "pt_valid": zpt_v,
    "roi_grid": z["roi_grid"][:1], "roi_mask": z["roi_mask"][:1],
    "R_frustum": z["R_frustum"][:1], "r_c": z["r_c"][:1], "z_init": z["z_init"][:1],
}})
for pn, p, o in zip(out_names, z_po, z_oo):
    assert np.all(np.isfinite(o)), f"Zero-point ONNX output non-finite: {{pn}}"
    assert float(np.max(np.abs(p.cpu().numpy() - o))) <= 2e-4, f"Zero-point ONNX parity failed: {{pn}}"
assert float(np.max(np.abs(z_oo[3]))) < 50.0, f"Zero-point ONNX valid_logit exploded: {{z_oo[3]}}"
print("PARITY_JSON:" + json.dumps({{"enc_max_diff": enc_diff, "by_b": by_b}}))
"""
        env_parity = dict(os.environ)
        env_parity["NVIDIA_TF32_OVERRIDE"] = "0"
        proc = subprocess.run([sys.executable, "-c", parity_script], env=env_parity, capture_output=True, text=True, check=True)
        parity_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("PARITY_JSON:")][-1]
        parity_res = json.loads(parity_line.split("PARITY_JSON:", 1)[1])
        enc_max_diff = float(parity_res["enc_max_diff"])
        parity_by_b = parity_res["by_b"]
    finally:
        if os.path.exists(tmp_npz_path):
            os.remove(tmp_npz_path)

    with torch.no_grad():
        pt_feat_map_t = img_enc(real_img)
        pt_feat_map = pt_feat_map_t.cpu().numpy()

    enc_fp32_ms = bench_torch(lambda: img_enc(real_img))
    enc_ort_ms = bench_ort(enc_sess, {"image": real_img.cpu().numpy()})

    by_batch: Dict[str, Any] = {}
    for B in [1, 4, 8, 16]:
        pt_f = get_slice("pt_feat", B)
        uv_g = get_slice("pt_uv_grid", B)
        pt_v = get_slice("pt_valid", B)
        rg = get_slice("roi_grid", B)
        rm = get_slice("roi_mask", B)
        R_fr = get_slice("R_frustum", B)
        rc = get_slice("r_c", B)
        zi = get_slice("z_init", B)
        feed = {
            "feat_map": pt_feat_map,
            "pt_feat": pt_f.cpu().numpy(),
            "pt_uv_grid": uv_g.cpu().numpy(),
            "pt_valid": pt_v.cpu().numpy(),
            "roi_grid": rg.cpu().numpy(),
            "roi_mask": rm.cpu().numpy(),
            "R_frustum": R_fr.cpu().numpy(),
            "r_c": rc.cpu().numpy(),
            "z_init": zi.cpu().numpy(),
        }
        head_torch_ms = bench_torch(lambda: inst_wrap(pt_feat_map_t, pt_f, uv_g, pt_v, rg, rm, R_fr, rc, zi))
        head_ort_ms = bench_ort(head_sess, feed)
        by_batch[str(B)] = {
            "parity_max_diff": parity_by_b[str(B)],
            "head_torch_fp32_ms": round(head_torch_ms, 3),
            "head_ort_ms": round(head_ort_ms, 3),
            "total_torch_fp32_ms": round(enc_fp32_ms + head_torch_ms, 3),
            "total_ort_ms": round(enc_ort_ms + head_ort_ms, 3),
        }

    return {
        "total_params": total_params,
        "infer_params": infer_params,
        "pruned_aux_params": aux_params,
        "encoder_onnx": enc_onnx,
        "head_onnx": head_onnx,
        "encoder_onnx_ops": enc_ops,
        "head_onnx_ops": head_ops,
        "encoder_parity_max_diff": enc_max_diff,
        "encoder_torch_fp32_ms": round(enc_fp32_ms, 3),
        "encoder_ort_ms": round(enc_ort_ms, 3),
        "ort_providers": enc_sess.get_providers(),
        "by_batch_size": by_batch,
    }


def render_comparison_sheet(
    ds: CuratedBaleDataset,
    preds_map: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]],
    out_png: str,
    title: str,
    max_rows: int = 6,
) -> None:
    """Pick representative instances (clean, bulge, tilted, dark, valid/invalid) and draw 3-col sheet."""
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    ft_preds = preds_map["M1_real_ft"]
    sy_preds = preds_map["M1_synth_baseline"]
    zcm_preds = preds_map.get("ZCM-Vertical", {})

    # Collect candidates across dataset
    cands: List[Dict[str, Any]] = []
    for i in range(len(ds)):
        item = ds[i]
        stem = item["stem"]
        for inst in item["instances"]:
            oid = int(inst["obj_id"])
            key = (stem, oid)
            if key not in ft_preds or key not in sy_preds:
                continue
            tier = inst["label_tier"]
            if tier == "uncertain_unlabeled":
                continue
            sp = sy_preds[key]
            fp = ft_preds[key]
            gain = (sp["ang_deg"] - fp["ang_deg"]) if inst["supervise_reg"] > 0.5 else (
                (sp["valid_prob"] - fp["valid_prob"]) * 30.0
            )
            cands.append({
                "frame_idx": i,
                "stem": stem,
                "obj_id": oid,
                "cond": inst["condition"],
                "tier": tier,
                "sup_reg": bool(inst["supervise_reg"] > 0.5),
                "inst": inst,
                "sp": sp,
                "fp": fp,
                "zp": zcm_preds.get(key),
                "gain": gain,
            })

    selected: List[Dict[str, Any]] = []
    seen_stems = set()
    # Priority buckets to ensure diverse visual representation
    buckets = [
        lambda c: c["cond"] == "bulge_real" and c["sup_reg"],
        lambda c: c["cond"] == "tilted_real" and c["sup_reg"],
        lambda c: c["cond"] == "clean_real" and c["sup_reg"] and c["sp"]["valid_prob"] < 0.5,
        lambda c: c["cond"] == "clean_real" and c["sup_reg"],
        lambda c: c["tier"] == "invalid_confirmed",
        lambda c: c["sup_reg"],
    ]
    for bfn in buckets:
        matches = sorted([c for c in cands if bfn(c)], key=lambda x: x["gain"], reverse=True)
        for m in matches:
            if (m["stem"], m["obj_id"]) in {(s["stem"], s["obj_id"]) for s in selected}:
                continue
            if m["stem"] in seen_stems and len(matches) > 1:
                continue
            selected.append(m)
            seen_stems.add(m["stem"])
            break
    # Top-up to max_rows if needed
    for c in sorted(cands, key=lambda x: x["gain"], reverse=True):
        if len(selected) >= max_rows:
            break
        if (c["stem"], c["obj_id"]) not in {(s["stem"], s["obj_id"]) for s in selected}:
            selected.append(c)

    if not selected:
        return

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16.5, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)

    for r_i, s in enumerate(selected):
        stem = s["stem"]
        oid = s["obj_id"]
        inst = s["inst"]
        sp, fp, zp = s["sp"], s["fp"], s["zp"]

        img_path = os.path.join(ds.data_dir, "images", f"{stem}{ds.img_ext}")
        msk_path = os.path.join(ds.data_dir, "masks", f"{stem}_inst.png")
        img_bgr = cv2.resize(cv2.imread(img_path, cv2.IMREAD_COLOR), (ds.W, ds.H))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # Mild display gamma lift if dark warehouse image so human can inspect features
        if float(img_rgb.mean()) < 40.0:
            img_disp = np.clip((img_rgb.astype(np.float32) / 255.0) ** (1.0 / 2.2) * 2.5, 0.0, 1.0)
            dark_note = " (gamma-lifted)"
        else:
            img_disp = img_rgb.astype(np.float32) / 255.0
            dark_note = ""

        inst_mask = cv2.resize(cv2.imread(msk_path, cv2.IMREAD_UNCHANGED), (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)
        mask_bool = inst_mask == (oid + 1)

        # Col 0: Mask overlay + projected 3D normal vectors around ROI
        ax0 = axes[r_i, 0]
        overlay = img_disp.copy()
        overlay[mask_bool] = overlay[mask_bool] * 0.55 + np.array([0.1, 0.55, 0.9], dtype=np.float32) * 0.45
        ax0.imshow(overlay)
        ys, xs = np.nonzero(mask_bool)
        if len(xs) > 0:
            x0, x1 = max(0, int(xs.min()) - 45), min(ds.W - 1, int(xs.max()) + 45)
            y0, y1 = max(0, int(ys.min()) - 35), min(ds.H - 1, int(ys.max()) + 35)
            ax0.set_xlim(x0, x1)
            ax0.set_ylim(y1, y0)
        u_c, v_c = float(inst["anchor_2d"][0]), float(inst["anchor_2d"][1])
        ax0.plot(u_c, v_c, "w*", markersize=8)

        def proj_arrow(pc_vec: np.ndarray, n_vec: np.ndarray, col: str, lbl: str, ls: str = "-") -> None:
            p_tip = pc_vec + 0.35 * n_vec
            if pc_vec[2] > 0.1 and p_tip[2] > 0.1:
                u0 = ds.K[0, 0] * pc_vec[0] / pc_vec[2] + ds.K[0, 2]
                v0 = ds.K[1, 1] * pc_vec[1] / pc_vec[2] + ds.K[1, 2]
                u1 = ds.K[0, 0] * p_tip[0] / p_tip[2] + ds.K[0, 2]
                v1 = ds.K[1, 1] * p_tip[1] / p_tip[2] + ds.K[1, 2]
                ax0.plot([u0, u1], [v0, v1], color=col, linestyle=ls, linewidth=2.3, label=lbl)

        if s["sup_reg"]:
            proj_arrow(inst["pc_cam_gt"], inst["n_cam_gt"], "#00FF00", "GT")
        proj_arrow(sp["p_c"], sp["n_cam"], "#FF8C00", f"M1_sy(v={sp['valid_prob']:.2f})", ls="--")
        proj_arrow(fp["p_c"], fp["n_cam"], "#00FFFF", f"M1_ft(v={fp['valid_prob']:.2f})", ls="-")
        if zp is not None:
            proj_arrow(zp["p_c"], zp["n_cam"], "#FF00FF", f"ZCM(v={zp['valid_prob']:.2f})", ls=":")
        ax0.set_title(f"{stem}#{oid} [{s['cond']}/{s['tier']}]{dark_note}", fontsize=9)
        ax0.legend(loc="upper right", fontsize=7, framealpha=0.75)
        ax0.axis("off")

        # Col 1 & 2: Frustum XZ & YZ cross-sections
        R_fr = inst["R_frustum"]
        pts_raw = inst["raw_pts_cam"]
        z_ref = float(inst["pc_cam_gt"][2]) if s["sup_reg"] else float(inst["z_init"])
        pc_ref = z_ref * inst["r_c"]

        def to_frustum_pts(pts: np.ndarray) -> np.ndarray:
            return (pts - pc_ref[None, :]) @ R_fr.T

        def to_frustum_plane(n_v: np.ndarray, p_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            n_f = R_fr @ n_v
            n_f /= (np.linalg.norm(n_f) + 1e-12)
            p_f = R_fr @ (p_v - pc_ref)
            return n_f, p_f

        pts_f = to_frustum_pts(pts_raw) if len(pts_raw) > 0 else np.zeros((0, 3))
        if len(pts_f) > 0:
            clip_m = (np.abs(pts_f[:, 0]) < 1.5) & (np.abs(pts_f[:, 1]) < 1.5) & (np.abs(pts_f[:, 2]) < 1.0)
            pts_f = pts_f[clip_m]

        for col_idx, (ax_idx, ax_name) in [(1, (0, "X_fr (m)")), (2, (1, "Y_fr (m)"))]:
            ax = axes[r_i, col_idx]
            if len(pts_f) > 0:
                ax.scatter(pts_f[:, ax_idx], pts_f[:, 2], s=10, c="#4C72B0", alpha=0.65, label="pts")
            ts = np.linspace(-0.55, 0.55, 25)

            def draw_slice(n_v: np.ndarray, p_v: np.ndarray, col: str, lbl: str, ls: str = "-") -> None:
                n_f, p_f = to_frustum_plane(n_v, p_v)
                nz = n_f[2]
                if abs(nz) < 1e-3:
                    return
                zs = p_f[2] - (n_f[ax_idx] * (ts - p_f[ax_idx])) / nz
                ax.plot(ts, zs, color=col, linestyle=ls, linewidth=2.0, label=lbl)

            if s["sup_reg"]:
                draw_slice(inst["n_cam_gt"], inst["pc_cam_gt"], "#00BB00", "GT")
                sy_lbl = f"M1_sy ({sp['ang_deg']:.1f}°, {sp['depth_mm']:.0f}mm)"
                ft_lbl = f"M1_ft ({fp['ang_deg']:.1f}°, {fp['depth_mm']:.0f}mm)"
                zc_lbl = f"ZCM ({zp['ang_deg']:.1f}°)" if zp is not None else ""
            else:
                sy_lbl = f"M1_sy (vp={sp['valid_prob']:.2f})"
                ft_lbl = f"M1_ft (vp={fp['valid_prob']:.2f})"
                zc_lbl = f"ZCM (vp={zp['valid_prob']:.2f})" if zp is not None else ""

            draw_slice(sp["n_cam"], sp["p_c"], "#FF8C00", sy_lbl, ls="--")
            draw_slice(fp["n_cam"], fp["p_c"], "#00AAAA", ft_lbl, ls="-")
            if zp is not None:
                draw_slice(zp["n_cam"], zp["p_c"], "#DD00DD", zc_lbl, ls=":")
            ax.axhline(0.0, color="#CCCCCC", linewidth=0.8)
            ax.set_xlim(-0.7, 0.7)
            ax.set_ylim(-0.35, 0.35)
            ax.set_xlabel(ax_name, fontsize=8)
            ax.set_ylabel("Z_fr (m)", fontsize=8)
            ax.grid(True, alpha=0.25)
            if col_idx == 1:
                ax.legend(loc="upper right", fontsize=6.8, framealpha=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load calib from curated dataset to construct T_cam_to_base
    with open(os.path.join(CURATED_DIR, "calib/camera_lidar_calib.json")) as f:
        calib = json.load(f)
    T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)
    T_cam_to_base = build_c4_to_base() @ T_c2l
    T_base_to_cam = np.linalg.inv(T_cam_to_base)

    # Load M1_synth_baseline & M1_real_ft
    m_synth = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device)
    ckpt_s = torch.load(CKPT_SYNTH, map_location="cpu", weights_only=False)
    m_synth.load_state_dict(ckpt_s["state_dict"], strict=True)
    m_synth.eval()

    m_ft = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device)
    ckpt_f = torch.load(CKPT_FT, map_location="cpu", weights_only=False)
    m_ft.load_state_dict(ckpt_f["state_dict"], strict=True)
    m_ft.eval()

    models = {"M1_synth_baseline": m_synth, "M1_real_ft": m_ft}

    # 1. test_daylight (4-way)
    print("Evaluating test_daylight (30f)...")
    ds_day = CuratedBaleDataset(CURATED_DIR, split="test_daylight", augment=False, is_real=True, enable_geo_aug=False)
    sum_day, preds_day = evaluate_dataset(
        ds_day, models, device, T_cam_to_base, T_base_to_cam, eval_zcm=True, eval_ransac=True
    )

    # 2. test_dark99 (4-way) + full 99-frame audit
    print("Evaluating test_dark99 (25f)...")
    ds_dark = CuratedBaleDataset(CURATED_DIR, split="test_dark99", augment=False, is_real=True, enable_geo_aug=False)
    sum_dark, preds_dark = evaluate_dataset(
        ds_dark, models, device, T_cam_to_base, T_base_to_cam, eval_zcm=True, eval_ransac=True
    )

    print("Evaluating full 99-frame old99 pass-rate audit...")
    sum_old99 = evaluate_full_99_audit(models, device, T_cam_to_base, T_base_to_cam)

    # 3. bale_v13_synth test split (non-forgetting check)
    print("Evaluating bale_v13_synth test split (70f)...")
    ds_syn = CuratedBaleDataset(SYNTH_DIR, split="test", augment=False, is_real=False, enable_geo_aug=False)
    sum_syn, _ = evaluate_dataset(
        ds_syn, models, device, None, None, eval_zcm=False, eval_ransac=True
    )

    # 4. Dual-stage ONNX export, parity & latency benchmark
    print("Exporting dual-stage ONNX (opset 17) & benchmarking...")
    onnx_report = export_and_benchmark_onnx(m_ft, ds_day, device)

    # 5. Render before/after contact sheets
    print("Rendering qualitative comparison sheets...")
    plot_day = os.path.join(PLOTS_DIR, "compare_test_daylight.png")
    plot_dark = os.path.join(PLOTS_DIR, "compare_test_dark99.png")
    render_comparison_sheet(ds_day, preds_day, plot_day, "Daylight Held-out Test: M1_synth_baseline vs M1_real_ft vs ZCM-Vertical", max_rows=6)
    render_comparison_sheet(ds_dark, preds_dark, plot_dark, "Dark-Warehouse Test (old99): M1_synth_baseline vs M1_real_ft vs ZCM-Vertical", max_rows=6)

    full_report = {
        "ft_checkpoint_epoch": int(ckpt_f.get("epoch", -1)),
        "ft_val_metrics": ckpt_f.get("val_metrics"),
        "test_daylight": sum_day,
        "test_dark99": sum_dark,
        "full_old99_audit": sum_old99,
        "bale_v13_synth_test": sum_syn,
        "onnx_benchmark": onnx_report,
        "plots": {"test_daylight": plot_day, "test_dark99": plot_dark},
    }
    out_json = os.path.join(OUT_DIR, "eval_comparison.json")
    with open(out_json, "w") as f:
        json.dump(full_report, f, indent=2)

    print("\n=== EVAL SUMMARY ===")
    for suite_name, sdict in [("test_daylight", sum_day), ("test_dark99", sum_dark), ("bale_v13_synth_test", sum_syn)]:
        print(f"\n[{suite_name}]")
        for mname, md in sdict.items():
            reg = md.get("regression") or {}
            val = md.get("validity") or {}
            print(
                f"  {mname:18s} | N={reg.get('normal_mean_deg')} p50={reg.get('normal_p50_deg')} p95={reg.get('normal_p95_deg')} deg | "
                f"Z_mae={reg.get('depth_mae_mm')} p95={reg.get('depth_p95_mm')} mm | body_p50={reg.get('body_res_p50_med_mm')} mm | "
                f"auroc={val.get('valid_auroc')} f1={val.get('valid_f1_at_0.5')} passA={val.get('tier_a_pass_rate')} fpB={val.get('tier_b_fp_rate')} allPass={val.get('all_pass_rate')}"
            )
    print("\n[full_old99_audit]", json.dumps(sum_old99, indent=2))
    print("\n[onnx_benchmark]", json.dumps(onnx_report["by_batch_size"], indent=2))
    print(f"Saved report -> {out_json}")


if __name__ == "__main__":
    main()
