#!/usr/bin/env python3
"""Build curated real-world v1.3 cotton-bale plane dataset & visual review contact sheets.

Sources (read-only via symlinks for images/masks):
  - 500-frame daylight delivery: /home/yunyi/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261201_500frames
  - 99-frame dark warehouse delivery: /home/yunyi/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003

Outputs (isolated under data/real_v13_curated/):
  - calib/camera_lidar_calib.json
  - images/*.png (symlinks)
  - masks/*_inst.png (symlinks)
  - pcd/*.pcd (binary v1.3 with relabeled point_label)
  - labels/*.json (v1.3 labels with label_tier & label_qc)
  - splits.json
  - raw_audit_records.json
  - review_panels/*.png
"""

import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.geometry import (
    compute_edt_anchor,
    frustum_rotation_from_ray,
    gram_schmidt_plane_basis,
    normal_orient_toward_cam,
    pinhole_ray,
    project_points_to_image,
    read_v13_pcd,
    transform_plane,
    write_v13_pcd,
)

DIR_500 = "/home/yunyi/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261201_500frames"
DIR_99 = "/home/yunyi/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003"
OUT_DIR = os.path.join(ROOT, "data/real_v13_curated")

TRAIN_EPISODES = {
    "clamp_agv_old_01_20261201_153138_002": 15,
    "clamp_agv_old_01_20261201_153217_004": 10,
    "clamp_agv_old_01_20261201_153313_005": 19,
    "clamp_agv_old_01_20261201_153430_007": 14,
    "clamp_agv_old_01_20261201_153518_010": 8,
    "clamp_agv_old_01_20261201_153603_012": 12,
    "clamp_agv_old_01_20261201_153623_013": 12,
}
VAL_EPISODES = {
    "clamp_agv_old_01_20261201_153355_006": 10,
    "clamp_agv_old_01_20261201_153449_008": 10,
}
TEST_DAYLIGHT_EPISODES = {
    "clamp_agv_old_01_20261201_153200_003": 10,
    "clamp_agv_old_01_20261201_153506_009": 10,
    "clamp_agv_old_01_20261201_153546_011": 10,
}

TARGET_W, TARGET_H = 640, 360


def make_transform(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Exact ZCM Eigen Rz(yaw) @ Ry(pitch) @ Rx(roll) rigid transform."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rz @ ry @ rx
    T[:3, 3] = [x, y, z]
    return T


def build_c4_to_base() -> np.ndarray:
    """Construct child4 -> base_link transform from configs/old_car/perception.yaml."""
    T_ppc_to_veh = make_transform(-0.97, 0.0, 2.525, 0.019, 0.01, -0.02)
    T_cpc4_to_ppc = make_transform(1.46, 0.05, -1.5, -1.55, -0.545, -1.565)
    return T_ppc_to_veh @ T_cpc4_to_ppc


def ransac_3d_unconstrained(
    pts: np.ndarray,
    n_iters: int = 200,
    tol: float = 0.025,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic unconstrained 3D RANSAC + progressive PCA refinement (0.04->0.03->0.025m)."""
    n_pts = len(pts)
    if n_pts < 3:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64), pts.mean(axis=0) if n_pts > 0 else np.zeros(3)

    rng = np.random.default_rng(seed)
    idx3 = rng.integers(0, n_pts, size=(n_iters, 3))
    # Ensure distinct indices where possible
    same01 = idx3[:, 0] == idx3[:, 1]
    idx3[same01, 1] = (idx3[same01, 1] + 1) % n_pts
    same02 = (idx3[:, 0] == idx3[:, 2]) | (idx3[:, 1] == idx3[:, 2])
    idx3[same02, 2] = (idx3[same02, 2] + 2) % n_pts

    p0 = pts[idx3[:, 0]]
    p1 = pts[idx3[:, 1]]
    p2 = pts[idx3[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-6

    score_pts = pts[rng.choice(n_pts, 800, replace=False)] if n_pts > 800 else pts

    if np.any(good):
        normals = normals[good] / norms[good, None]
        origins = p0[good]
        d_orig = np.einsum("ij,ij->i", normals, origins)
        dists = np.abs(normals @ score_pts.T - d_orig[:, None])
        counts = np.sum(dists <= tol, axis=1)
        best_k = int(np.argmax(counts))
        n_fit = normal_orient_toward_cam(normals[best_k])
        p_fit = origins[best_k].copy()
    else:
        mu = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
        n_fit = normal_orient_toward_cam(vt[-1])
        p_fit = mu

    return n_fit, p_fit


def progressive_pca_refine(
    pts: np.ndarray,
    n_init: np.ndarray,
    p_init: np.ndarray,
    thresholds: Tuple[float, ...] = (0.04, 0.03, 0.025),
) -> Tuple[np.ndarray, np.ndarray]:
    n_cur = normal_orient_toward_cam(n_init)
    p_cur = p_init.copy()
    for t in thresholds:
        inl = np.abs((pts - p_cur) @ n_cur) <= t
        if int(np.sum(inl)) >= 6:
            ip = pts[inl]
            mu = ip.mean(axis=0)
            _, _, vt = np.linalg.svd(ip - mu, full_matrices=False)
            n_cur = normal_orient_toward_cam(vt[-1])
            p_cur = mu
    return n_cur, p_cur


def intersect_ray_plane(n_cam: np.ndarray, p0_cam: np.ndarray, r_c: np.ndarray) -> Tuple[float, np.ndarray, float]:
    denom = float(np.dot(n_cam, r_c))
    if abs(denom) < 1e-5:
        return 999.0, 999.0 * r_c, denom
    z_c = float(np.dot(n_cam, p0_cam) / denom)
    return z_c, z_c * r_c, denom


def compute_inplane_spans(pts_cam: np.ndarray, n_cam: np.ndarray, pc_cam: np.ndarray) -> Tuple[float, float]:
    if len(pts_cam) < 3:
        return 0.0, 0.0
    ev1, ev2 = gram_schmidt_plane_basis(n_cam)
    rel = pts_cam - pc_cam[None, :]
    u_coords = rel @ ev1
    v_coords = rel @ ev2
    span_u = float(np.percentile(u_coords, 98) - np.percentile(u_coords, 2))
    span_v = float(np.percentile(v_coords, 98) - np.percentile(v_coords, 2))
    return max(0.0, span_u), max(0.0, span_v)


def angle_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    d = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    return math.degrees(math.acos(d))


def select_frames() -> Tuple[List[Dict[str, Any]], Dict[str, List[str]], Dict[str, str]]:
    """Build deterministic, episode-grouped split frame list."""
    with open(os.path.join(DIR_500, "summary.json")) as f:
        sum500 = json.load(f)
    ep_to_frames: Dict[str, List[Tuple[int, str]]] = {}
    for idx, fmeta in enumerate(sum500["per_frame"], start=1):
        ep = fmeta["source_episode"]
        stem = f"frame_{idx:06d}"
        ep_to_frames.setdefault(ep, []).append((idx, stem))

    records: List[Dict[str, Any]] = []
    splits: Dict[str, List[str]] = {"train": [], "val": [], "test_daylight": [], "test_dark99": []}
    episode_map: Dict[str, str] = {}

    def add_group(ep_dict: Dict[str, int], split_name: str) -> None:
        for ep, k in ep_dict.items():
            avail = sorted(ep_to_frames[ep], key=lambda x: x[0])
            picks = np.linspace(0, len(avail) - 1, k, dtype=int)
            for p_idx in picks:
                fnum, orig_stem = avail[int(p_idx)]
                out_stem = f"d500_{orig_stem}"
                splits[split_name].append(out_stem)
                episode_map[out_stem] = ep
                records.append({
                    "split": split_name,
                    "source_dir": DIR_500,
                    "source_episode": ep,
                    "orig_stem": orig_stem,
                    "out_stem": out_stem,
                    "frame_num": fnum,
                })

    add_group(TRAIN_EPISODES, "train")
    add_group(VAL_EPISODES, "val")
    add_group(TEST_DAYLIGHT_EPISODES, "test_daylight")

    old99_stems = sorted(
        os.path.splitext(fn)[0]
        for fn in os.listdir(os.path.join(DIR_99, "prelabels"))
        if fn.endswith(".json")
    )
    picks99 = np.linspace(0, len(old99_stems) - 1, 25, dtype=int)
    for p_idx in picks99:
        orig_stem = old99_stems[int(p_idx)]
        out_stem = f"dark99_{orig_stem}"
        splits["test_dark99"].append(out_stem)
        episode_map[out_stem] = "clamp_agv_old_01_20261122_172448_003"
        records.append({
            "split": "test_dark99",
            "source_dir": DIR_99,
            "source_episode": "clamp_agv_old_01_20261122_172448_003",
            "orig_stem": orig_stem,
            "out_stem": out_stem,
            "frame_num": int(orig_stem.split("_")[1]),
        })

    return records, splits, episode_map


def render_review_sheets(
    items: List[Dict[str, Any]],
    prefix: str,
    out_panel_dir: str,
    K_640: np.ndarray,
    rows_per_sheet: int = 4,
) -> List[str]:
    """Render 4-row contact sheets: [RGB+mask+normal | Top-down Frustum XZ | Side Frustum YZ]."""
    saved = []
    if not items:
        return saved

    for chunk_idx in range(0, len(items), rows_per_sheet):
        chunk = items[chunk_idx : chunk_idx + rows_per_sheet]
        n_rows = len(chunk)
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4.3 * n_rows), squeeze=False)
        for r, item in enumerate(chunk):
            img_rgb = item["img_rgb"]
            inst_bool = item["inst_bool"]
            u_c, v_c = item["u_c"], item["v_c"]
            pts_loc = item["pts_loc"]
            pt_lbls = item["pt_lbls_vis"]  # 1=body, 0=bulge, -1=bg

            # Col 0: RGB crop + contour + EDT dot + projected normal arrows
            ax0 = axes[r, 0]
            ys, xs = np.nonzero(inst_bool)
            if len(xs) > 0:
                x0, x1 = max(0, int(xs.min()) - 28), min(TARGET_W, int(xs.max()) + 28)
                y0, y1 = max(0, int(ys.min()) - 28), min(TARGET_H, int(ys.max()) + 28)
            else:
                x0, x1, y0, y1 = 0, TARGET_W, 0, TARGET_H
            ax0.imshow(img_rgb[y0:y1, x0:x1])
            # Mask contour
            cnts, _ = cv2.findContours(inst_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                pts_c = c.reshape(-1, 2)
                ax0.plot(pts_c[:, 0] - x0, pts_c[:, 1] - y0, color="#00ffff", lw=1.5)
            ax0.scatter([u_c - x0], [v_c - y0], c="white", edgecolors="black", s=55, zorder=5)

            # Projected normal arrow (GT / candidate)
            def draw_arrow(n_cam_vec, pc_cam_vec, col, lbl, ls="-"):
                if n_cam_vec is None or pc_cam_vec is None:
                    return
                tip = pc_cam_vec + 0.45 * n_cam_vec
                if tip[2] > 0.1 and pc_cam_vec[2] > 0.1:
                    u0 = K_640[0, 0] * pc_cam_vec[0] / pc_cam_vec[2] + K_640[0, 2]
                    v0 = K_640[1, 1] * pc_cam_vec[1] / pc_cam_vec[2] + K_640[1, 2]
                    u1 = K_640[0, 0] * tip[0] / tip[2] + K_640[0, 2]
                    v1 = K_640[1, 1] * tip[1] / tip[2] + K_640[1, 2]
                    ax0.plot([u0 - x0, u1 - x0], [v0 - y0, v1 - y0], color=col, ls=ls, lw=2.5, label=lbl)

            if item.get("vis_n_cam") is not None:
                draw_arrow(item["vis_n_cam"], item["vis_pc_cam"], "#00e676", item.get("vis_label", "Cand"))
            if item.get("alt_n_cam") is not None:
                draw_arrow(item["alt_n_cam"], item["alt_pc_cam"], "#ff5252", item.get("alt_label", "OwnFit"), ls="--")

            ax0.set_xlim(0, max(1, x1 - x0))
            ax0.set_ylim(max(1, y1 - y0), 0)
            ax0.axis("off")
            title0 = (
                f"{item['out_stem']} #{item['obj_id']} [{item['split']}]\n"
                f"tier={item['label_tier']} | {item['qc_str']}"
            )
            ax0.set_title(title0, fontsize=9.5, fontweight="bold")
            if item.get("vis_n_cam") is not None or item.get("alt_n_cam") is not None:
                ax0.legend(loc="lower right", fontsize=8, framealpha=0.75)

            # Col 1 & Col 2: Top-down XZ and Side YZ frustum profiles (note: z<0 = closer to sensor)
            for ax_idx, (dim_x, xlab) in [(1, (0, "Frustum X (m)")), (2, (1, "Frustum Y (m)"))]:
                ax = axes[r, ax_idx]
                if len(pts_loc) > 0:
                    m_bg = pt_lbls == -1
                    m_bul = pt_lbls == 0
                    m_bod = pt_lbls == 1
                    if np.any(m_bg):
                        ax.scatter(pts_loc[m_bg, dim_x], pts_loc[m_bg, 2], c="#9e9e9e", s=8, alpha=0.5, label="bg(-1)")
                    if np.any(m_bod):
                        ax.scatter(pts_loc[m_bod, dim_x], pts_loc[m_bod, 2], c="#1e88e5", s=12, alpha=0.75, label="body(1)")
                    if np.any(m_bul):
                        ax.scatter(pts_loc[m_bul, dim_x], pts_loc[m_bul, 2], c="#e53935", marker="^", s=22, alpha=0.85, label="bulge(0)")

                    # Draw plane cross-section line in frustum local frame
                    for p_n, p_pc, col, ls, lbl in [
                        (item.get("vis_n_loc"), item.get("vis_pc_loc"), "#00c853", "-", item.get("vis_label", "Cand")),
                        (item.get("alt_n_loc"), item.get("alt_pc_loc"), "#ff1744", "--", item.get("alt_label", "OwnFit")),
                    ]:
                        if p_n is None or p_pc is None or abs(p_n[2]) < 0.15:
                            continue
                        xs_line = np.linspace(-0.65, 0.65, 50)
                        d_loc = float(np.dot(p_n, p_pc))
                        zs_line = (d_loc - p_n[dim_x] * xs_line) / p_n[2]
                        ax.plot(xs_line, zs_line, color=col, ls=ls, lw=2.2, label=lbl)

                    ax.set_xlim(-0.75, 0.75)
                    ax.set_ylim(0.55, -0.55)  # negative Z (closer to camera) on top
                ax.axhline(0.0, color="gray", lw=0.6, ls=":")
                ax.grid(alpha=0.3)
                ax.set_xlabel(xlab, fontsize=8.5)
                ax.set_ylabel("Frustum Z (m, up=closer)", fontsize=8.5)
                ax.set_title("Top-Down XZ" if ax_idx == 1 else "Side YZ", fontsize=9.5)
                if r == 0 and ax_idx == 1:
                    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.8)

        plt.tight_layout()
        out_fn = f"{prefix}_{chunk_idx // rows_per_sheet + 1:02d}.png"
        out_path = os.path.join(out_panel_dir, out_fn)
        plt.savefig(out_path, dpi=130)
        plt.close(fig)
        saved.append(out_fn)
    return saved


def main() -> None:
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for sub in ["calib", "images", "masks", "pcd", "labels", "review_panels"]:
        os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)

    calib_src = os.path.join(DIR_500, "calib/camera_lidar_calib.json")
    shutil.copy2(calib_src, os.path.join(OUT_DIR, "calib/camera_lidar_calib.json"))
    with open(calib_src) as f:
        calib = json.load(f)

    orig_w, orig_h = int(calib["camera"]["width"]), int(calib["camera"]["height"])
    K_640 = np.array(calib["camera"]["cam_K"], dtype=np.float64)
    K_640[0, :] *= float(TARGET_W) / float(orig_w)
    K_640[1, :] *= float(TARGET_H) / float(orig_h)
    T_l2c = np.array(calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)
    T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)
    T_c4_to_base = build_c4_to_base()
    T_cam_to_base = T_c4_to_base @ T_c2l

    # Verify T_c4_to_base axis convention
    fwd_base = T_c4_to_base[:3, :3] @ np.array([0.0, 0.0, 1.0])
    assert fwd_base[0] > 0.80, f"Unexpected T_c4_to_base forward axis: {fwd_base}"

    frame_recs, splits, episode_map = select_frames()
    with open(os.path.join(OUT_DIR, "splits.json"), "w") as f:
        json.dump({**splits, "episode_map": episode_map}, f, indent=2)

    a2_items: List[Dict[str, Any]] = []
    test_review_items: List[Dict[str, Any]] = []
    a1_pool: List[Dict[str, Any]] = []
    b_pool: List[Dict[str, Any]] = []
    train_salvage_pool: List[Dict[str, Any]] = []
    all_audit_records: List[Dict[str, Any]] = []

    axis_check_done = False

    for f_rec in frame_recs:
        sdir = f_rec["source_dir"]
        orig_stem = f_rec["orig_stem"]
        out_stem = f_rec["out_stem"]
        split = f_rec["split"]
        fnum = f_rec["frame_num"]

        img_src = os.path.join(sdir, "images", f"{orig_stem}.png")
        msk_src = os.path.join(sdir, "masks", f"{orig_stem}_inst.png")
        pcd_src = os.path.join(sdir, "pcd", f"{orig_stem}.pcd")
        pre_src = os.path.join(sdir, "prelabels", f"{orig_stem}.json")

        os.symlink(img_src, os.path.join(OUT_DIR, "images", f"{out_stem}.png"))
        os.symlink(msk_src, os.path.join(OUT_DIR, "masks", f"{out_stem}_inst.png"))

        img_bgr = cv2.imread(img_src, cv2.IMREAD_COLOR)
        img_rgb_640 = cv2.cvtColor(
            cv2.resize(img_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        inst_mask_orig = cv2.imread(msk_src, cv2.IMREAD_UNCHANGED)
        inst_mask = cv2.resize(inst_mask_orig, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)

        pcd = read_v13_pcd(pcd_src).copy()
        with open(pre_src) as f:
            lbl = json.load(f)

        pts_lidar = np.stack([pcd["x"], pcd["y"], pcd["z"]], axis=-1).astype(np.float64)
        pts_cam_all, u_all, v_all, valid_z = project_points_to_image(pts_lidar, T_l2c, K_640)

        if not axis_check_done and len(pts_cam_all[valid_z]) > 500:
            pts_base_all = (T_cam_to_base[:3, :3] @ pts_cam_all[valid_z].T).T + T_cam_to_base[:3, 3]
            v_valid = v_all[valid_z]
            q25, q75 = np.percentile(v_valid, [25, 75])
            z_top = float(np.median(pts_base_all[v_valid <= q25, 2]))
            z_bot = float(np.median(pts_base_all[v_valid >= q75, 2]))
            assert z_top > z_bot + 0.15, f"T_c4_to_base Z sanity failed: z_top={z_top:.2f}, z_bot={z_bot:.2f}"
            axis_check_done = True

        u_int = np.round(u_all).astype(np.int32)
        v_int = np.round(v_all).astype(np.int32)
        in_fov = valid_z & (u_int >= 0) & (u_int < TARGET_W) & (v_int >= 0) & (v_int < TARGET_H)
        mask_at_pt = np.zeros(len(pts_cam_all), dtype=np.int32)
        mask_at_pt[in_fov] = inst_mask[v_int[in_fov], u_int[in_fov]]

        # Pass 1: independent 3D RANSAC + progressive PCA on every instance
        inst_states: List[Dict[str, Any]] = []
        for obj in lbl["pcd"]["objs"]:
            oid = int(obj["id"])
            inst_bool = inst_mask == (oid + 1)
            has_mask = bool(np.any(inst_bool))
            u_c, v_c, edt_map = compute_edt_anchor(inst_bool)
            r_c = pinhole_ray(u_c, v_c, K_640)
            R_fr = frustum_rotation_from_ray(r_c)

            sel = in_fov & (mask_at_pt == (oid + 1)) & (pts_cam_all[:, 2] > 0.25)
            sel_idx = np.nonzero(sel)[0]
            n_raw = len(sel_idx)

            st: Dict[str, Any] = {
                "obj": obj,
                "oid": oid,
                "inst_bool": inst_bool,
                "u_c": u_c,
                "v_c": v_c,
                "r_c": r_c,
                "R_fr": R_fr,
                "sel_idx": sel_idx,
                "n_raw": n_raw,
                "label_tier": "uncertain_unlabeled",
                "condition": "uncertain_real",
                "valid": 0,
                "n_cam": None,
                "pc_cam": None,
                "z_c": None,
                "plane_size": None,
                "needs_review": False,
            }

            if (not has_mask) or n_raw < 12:
                st["label_tier"] = "invalid_confirmed"
                st["condition"] = "sparse_invalid"
                st["valid"] = 0
                st["qc"] = {"n_raw": n_raw, "n_fg": n_raw}
                inst_states.append(st)
                continue

            pts_cam = pts_cam_all[sel_idx]
            z_vals = pts_cam[:, 2]
            z_p15 = float(np.percentile(z_vals, 15))
            fg_mask = z_vals <= (z_p15 + 0.80)
            fg_idx = sel_idx[fg_mask]
            pts_fg = pts_cam[fg_mask]
            n_fg = len(pts_fg)

            if n_fg < 12:
                st["label_tier"] = "invalid_confirmed"
                st["condition"] = "sparse_invalid"
                st["valid"] = 0
                st["qc"] = {"n_raw": n_raw, "n_fg": n_fg}
                inst_states.append(st)
                continue

            ui_fg = np.clip(np.round(u_all[fg_idx]).astype(np.int32), 0, TARGET_W - 1)
            vi_fg = np.clip(np.round(v_all[fg_idx]).astype(np.int32), 0, TARGET_H - 1)
            edt_fg = edt_map[vi_fg, ui_fg]
            edt_thresh = max(2.0, 0.12 * float(edt_map.max()))
            core_mask = edt_fg >= edt_thresh
            pts_core = pts_fg[core_mask] if int(np.sum(core_mask)) >= 20 else pts_fg

            seed_base = 1000 + fnum * 100 + oid
            n_c0, p_c0 = ransac_3d_unconstrained(pts_core, n_iters=200, tol=0.025, seed=seed_base)
            n_core, p_core = progressive_pca_refine(pts_fg, n_c0, p_c0)

            n_f0, p_f0 = ransac_3d_unconstrained(pts_fg, n_iters=200, tol=0.025, seed=seed_base + 7)
            n_full, p_full = progressive_pca_refine(pts_fg, n_f0, p_f0)

            z_c_core, pc_core, denom = intersect_ray_plane(n_core, p_core, r_c)
            z_c_full, pc_full, _ = intersect_ray_plane(n_full, p_full, r_c)

            ang_cf = angle_deg(n_core, n_full)
            z_diff_cf = abs(z_c_core - z_c_full)

            d_core_pts = np.abs((pts_core - pc_core[None, :]) @ n_core)
            core_inl3 = float(np.mean(d_core_pts <= 0.03))
            core_p90 = float(np.percentile(d_core_pts, 90))

            signed_fg = (pts_fg - pc_core[None, :]) @ n_core
            fg_abs = np.abs(signed_fg)
            fg_inl3 = float(np.mean(fg_abs <= 0.03))
            fg_inl5 = float(np.mean(fg_abs <= 0.05))
            fg_p90 = float(np.percentile(fg_abs, 90))
            fg_bulge_frac = float(np.mean(signed_fg > 0.05))

            signed_raw = (pts_cam - pc_core[None, :]) @ n_core
            inliers_4cm = pts_cam[np.abs(signed_raw) <= 0.04]
            span_u, span_v = compute_inplane_spans(inliers_4cm if len(inliers_4cm) >= 3 else pts_fg, n_core, pc_core)

            n_lidar = T_c2l[:3, :3] @ n_core
            n_lidar /= np.linalg.norm(n_lidar) + 1e-12
            n_base = T_c4_to_base[:3, :3] @ n_lidar
            n_base /= np.linalg.norm(n_base) + 1e-12
            tilt_base_deg = math.degrees(math.asin(float(np.clip(abs(n_base[2]), -1.0, 1.0))))

            pts_fg_base = (T_cam_to_base[:3, :3] @ pts_fg.T).T + T_cam_to_base[:3, 3]
            centroid_base = pts_fg_base.mean(axis=0)

            qc = {
                "n_raw": n_raw,
                "n_fg": n_fg,
                "n_core": int(len(pts_core)),
                "core_inl3": round(core_inl3, 4),
                "core_p90_mm": round(core_p90 * 1000.0, 2),
                "fg_inl3": round(fg_inl3, 4),
                "fg_inl5": round(fg_inl5, 4),
                "fg_p90_mm": round(fg_p90 * 1000.0, 2),
                "fg_bulge_frac": round(fg_bulge_frac, 4),
                "ang_cf_deg": round(ang_cf, 2),
                "z_diff_cf_mm": round(z_diff_cf * 1000.0, 2),
                "tilt_base_deg": round(tilt_base_deg, 2),
                "span_uv": [round(span_u, 3), round(span_v, 3)],
                "z_c_core": round(z_c_core, 4),
            }
            st.update({
                "pts_cam": pts_cam,
                "pts_fg": pts_fg,
                "fg_idx": fg_idx,
                "z_fg_med": float(np.median(pts_fg[:, 2])),
                "n_core": n_core,
                "pc_core": pc_core,
                "z_c_core": z_c_core,
                "centroid_base": centroid_base,
                "qc": qc,
                "pass1_resolved": False,
            })

            # Strict Pass 1 rules
            if abs(float(n_lidar[2])) < 0.50 or abs(float(n_base[2])) > 0.65 or denom > -0.35:
                st["label_tier"] = "invalid_confirmed"
                st["condition"] = "non_frontal"
                st["valid"] = 0
                st["pass1_resolved"] = True
            elif min(span_u, span_v) < 0.12 and n_fg < 25:
                st["label_tier"] = "invalid_confirmed"
                st["condition"] = "sliver_invalid"
                st["valid"] = 0
                st["pass1_resolved"] = True
            elif (
                n_fg >= 40
                and core_inl3 >= 0.80
                and core_p90 <= 0.035
                and fg_inl5 >= 0.70
                and fg_bulge_frac <= 0.06
                and ang_cf <= 6.0
                and z_diff_cf <= 0.035
                and 0.40 <= z_c_core <= 10.0
                and abs(z_c_core - float(np.median(pts_fg[:, 2]))) <= 0.35
                and max(span_u, span_v) >= 0.30
                and min(span_u, span_v) >= 0.18
            ):
                st["label_tier"] = "clean_auto"
                st["condition"] = "tilted_real" if tilt_base_deg > 5.0 else "clean_real"
                st["valid"] = 1
                st["n_cam"] = n_core
                st["pc_cam"] = pc_core
                st["z_c"] = z_c_core
                st["plane_size"] = [round(span_u, 4), round(span_v, 4)]
                st["pass1_resolved"] = True

            inst_states.append(st)

        # Pass 2: Same-column clean 3D neighbor recovery for real bulging/torn bales
        clean_a1 = [s for s in inst_states if s["label_tier"] == "clean_auto"]
        for st in inst_states:
            if st.get("pass1_resolved", True):
                continue
            qc = st["qc"]
            pts_fg = st["pts_fg"]
            n_fg = len(pts_fg)

            # Find best same-column clean neighbor
            best_nb = None
            best_dz = 1e9
            cur_c = st["centroid_base"]
            for nb in clean_a1:
                nb_c = nb["centroid_base"]
                dxy = float(math.hypot(nb_c[0] - cur_c[0], nb_c[1] - cur_c[1]))
                dz = abs(float(nb_c[2] - cur_c[2]))
                if dxy <= 0.55 and 0.20 <= dz <= 1.15 and dz < best_dz:
                    best_dz = dz
                    best_nb = nb

            recovered = False
            nb_cand_info = None
            if best_nb is not None and n_fg >= 25:
                n_nb = best_nb["n_cam"]
                d_nb = float(np.dot(best_nb["pc_cam"], n_nb))
                s_proj = pts_fg @ n_nb
                d_grid = np.arange(d_nb - 0.12, d_nb + 0.1201, 0.002)
                counts = np.sum(np.abs(s_proj[:, None] - d_grid[None, :]) <= 0.025, axis=0)
                max_cnt = int(np.max(counts))
                if max_cnt >= 15:
                    eligible = np.nonzero(counts >= 0.90 * max_cnt)[0]
                    # Ascending d_grid: earliest index is most negative (most recessed behind protruding cloth)
                    d_body = float(d_grid[int(eligible[0])])
                    body_pts = pts_fg[np.abs(s_proj - d_body) <= 0.035]
                    front_pts = pts_fg[(s_proj - d_body) > 0.045]

                    n_body = n_nb.copy()
                    sp_u, sp_v = compute_inplane_spans(body_pts, n_body, body_pts.mean(axis=0)) if len(body_pts) >= 3 else (0.0, 0.0)
                    if len(body_pts) >= 50 and min(sp_u, sp_v) >= 0.20:
                        mu_b = body_pts.mean(axis=0)
                        _, _, vt_b = np.linalg.svd(body_pts - mu_b, full_matrices=False)
                        n_pca = normal_orient_toward_cam(vt_b[-1])
                        if angle_deg(n_pca, n_nb) <= 6.0 and float(np.dot(n_pca, st["r_c"])) < -0.35:
                            n_body = n_pca
                            d_body = float(np.dot(mu_b, n_body))
                            sp_u, sp_v = compute_inplane_spans(body_pts, n_body, mu_b)

                    z_c_nb, pc_nb, denom_nb = intersect_ray_plane(n_body, (d_body * n_body), st["r_c"])
                    if denom_nb < -0.35 and 0.40 <= z_c_nb <= 10.0 and abs(z_c_nb - st["z_fg_med"]) <= 0.45:
                        nb_cand_info = (n_body, pc_nb, z_c_nb, sp_u, sp_v, len(body_pts), len(front_pts), best_nb["oid"])

                    if (
                        (qc["fg_bulge_frac"] >= 0.04 or qc["fg_p90_mm"] > 40.0)
                        and len(body_pts) >= 25
                        and (len(body_pts) / n_fg) >= 0.30
                        and (len(front_pts) / n_fg) >= 0.05
                        and denom_nb < -0.35
                        and 0.40 <= z_c_nb <= 10.0
                        and abs(z_c_nb - st["z_fg_med"]) <= 0.45
                    ):
                        st["label_tier"] = "neighbor_recovered"
                        st["condition"] = "bulge_real"
                        st["valid"] = 1
                        st["n_cam"] = n_body
                        st["pc_cam"] = pc_nb
                        st["z_c"] = z_c_nb
                        st["plane_size"] = [round(sp_u, 4), round(sp_v, 4)]
                        st["needs_review"] = True
                        qc["nb_oid"] = best_nb["oid"]
                        qc["nb_dz_m"] = round(best_dz, 3)
                        qc["body_frac"] = round(len(body_pts) / n_fg, 3)
                        qc["front_frac"] = round(len(front_pts) / n_fg, 3)
                        recovered = True

            if not recovered:
                if qc["fg_p90_mm"] > 140.0 and qc["fg_inl5"] < 0.45:
                    st["label_tier"] = "invalid_review"
                    st["condition"] = "deformed_invalid"
                    st["valid"] = 0
                    st["needs_review"] = True
                else:
                    st["label_tier"] = "uncertain_unlabeled"
                    st["condition"] = "uncertain_real"
                    st["valid"] = 0
                    if nb_cand_info is not None:
                        st["nb_cand_info"] = nb_cand_info

        # Write relabeled PCD point_label and JSON objs
        new_objs = []
        for st in inst_states:
            oid = st["oid"]
            sel_idx = st["sel_idx"]
            tier = st["label_tier"]
            if st["valid"] == 1 and st["n_cam"] is not None:
                n_cam = st["n_cam"]
                pc_cam = st["pc_cam"]
                pts_cam = st["pts_cam"]
                signed_d = (pts_cam - pc_cam[None, :]) @ n_cam
                lbl_arr = np.full(len(pts_cam), -1, dtype=np.int32)
                lbl_arr[np.abs(signed_d) <= 0.04] = 1
                lbl_arr[(signed_d > 0.04) & (signed_d <= 0.45)] = 0
                pcd["point_label"][sel_idx] = lbl_arr

                n_lidar, pc_lidar = transform_plane(n_cam, pc_cam, T_c2l)
                if n_lidar[2] > 0.0:
                    # Should never happen for valid frontal planes, check safely
                    n_lidar_vis = n_lidar.copy()
                else:
                    n_lidar_vis = n_lidar
                new_objs.append({
                    "id": oid,
                    "plane_normal": [round(float(x), 6) for x in n_lidar_vis],
                    "depth_point": [round(float(x), 5) for x in pc_lidar],
                    "plane_size": st["plane_size"],
                    "valid": 1,
                    "condition": st["condition"],
                    "label_tier": tier,
                    "label_qc": st["qc"],
                })
            else:
                if len(sel_idx) > 0:
                    pcd["point_label"][sel_idx] = -1
                new_objs.append({
                    "id": oid,
                    "plane_normal": None,
                    "depth_point": None,
                    "plane_size": None,
                    "valid": 0,
                    "condition": st["condition"],
                    "label_tier": tier,
                    "label_qc": st["qc"],
                })

            all_audit_records.append({
                "split": split,
                "out_stem": out_stem,
                "source_episode": f_rec["source_episode"],
                "obj_id": oid,
                "label_tier": tier,
                "condition": st["condition"],
                "valid": st["valid"],
                "qc": st["qc"],
            })

            # Collect visual review panels
            def build_panel_item(vis_n, vis_pc, vis_lbl, alt_n=None, alt_pc=None, alt_lbl=""):
                pts_cam_s = st.get("pts_cam", np.zeros((0, 3)))
                if len(pts_cam_s) > 0:
                    pc_ref = vis_pc if vis_pc is not None else st["pc_core"]
                    pts_loc = (pts_cam_s - pc_ref[None, :]) @ st["R_fr"].T
                    keep = np.abs(pts_loc[:, 2]) < 0.60
                    pts_loc = pts_loc[keep]
                    pt_lbls_vis = pcd["point_label"][sel_idx][keep]
                else:
                    pts_loc = np.zeros((0, 3))
                    pt_lbls_vis = np.zeros((0,), dtype=np.int32)
                qc = st["qc"]
                qc_str = (
                    f"fg={qc.get('n_fg',0)} inl3={qc.get('core_inl3',0):.2f} "
                    f"bul={qc.get('fg_bulge_frac',0):.2f} p90={qc.get('fg_p90_mm',0):.0f}mm"
                )
                return {
                    "split": split,
                    "out_stem": out_stem,
                    "obj_id": oid,
                    "label_tier": tier,
                    "qc_str": qc_str,
                    "img_rgb": img_rgb_640,
                    "inst_bool": st["inst_bool"],
                    "u_c": st["u_c"],
                    "v_c": st["v_c"],
                    "pts_loc": pts_loc,
                    "pt_lbls_vis": pt_lbls_vis,
                    "vis_n_cam": vis_n,
                    "vis_pc_cam": vis_pc,
                    "vis_n_loc": (st["R_fr"] @ vis_n) if vis_n is not None else None,
                    "vis_pc_loc": ((vis_pc - (vis_pc if vis_pc is not None else st["pc_core"])) @ st["R_fr"].T) if vis_pc is not None else None,
                    "vis_label": vis_lbl,
                    "alt_n_cam": alt_n,
                    "alt_pc_cam": alt_pc,
                    "alt_n_loc": (st["R_fr"] @ alt_n) if alt_n is not None else None,
                    "alt_pc_loc": ((alt_pc - (vis_pc if vis_pc is not None else st["pc_core"])) @ st["R_fr"].T) if alt_pc is not None else None,
                    "alt_label": alt_lbl,
                    "sort_bulge": qc.get("fg_bulge_frac", 0.0),
                }

            if tier == "neighbor_recovered":
                a2_items.append(
                    build_panel_item(
                        st["n_cam"], st["pc_cam"], f"NbRec(#{st['qc']['nb_oid']})",
                        st["n_core"], st["pc_core"], "OwnFit"
                    )
                )
            elif split in ("test_daylight", "test_dark99") and (
                tier == "invalid_review"
                or (tier == "uncertain_unlabeled" and (st["qc"].get("fg_bulge_frac", 0.0) >= 0.05 or 0.60 <= st["qc"].get("core_inl3", 0.0) <= 0.80))
                or (tier == "clean_auto" and st["qc"].get("fg_bulge_frac", 0.0) >= 0.05)
            ):
                nb_info = st.get("nb_cand_info")
                if nb_info is not None:
                    test_review_items.append(
                        build_panel_item(nb_info[0], nb_info[1], f"NbCand(#{nb_info[7]})", st.get("n_core"), st.get("pc_core"), "OwnFit")
                    )
                else:
                    test_review_items.append(
                        build_panel_item(st.get("n_core"), st.get("pc_core"), "OwnFit")
                    )
            elif tier == "clean_auto":
                a1_pool.append(build_panel_item(st["n_cam"], st["pc_cam"], "CleanA1"))
            elif tier == "invalid_confirmed" and st["condition"] in ("non_frontal", "sliver_invalid"):
                b_pool.append(build_panel_item(st.get("n_core"), st.get("pc_core"), st["condition"]))
            elif split == "train" and tier == "uncertain_unlabeled" and st["qc"].get("fg_bulge_frac", 0.0) >= 0.05:
                nb_info = st.get("nb_cand_info")
                if nb_info is not None:
                    train_salvage_pool.append(
                        build_panel_item(nb_info[0], nb_info[1], f"NbCand(#{nb_info[7]})", st.get("n_core"), st.get("pc_core"), "OwnFit")
                    )
                else:
                    train_salvage_pool.append(build_panel_item(st.get("n_core"), st.get("pc_core"), "OwnFit"))

        # Save PCD and JSON
        write_v13_pcd(os.path.join(OUT_DIR, "pcd", f"{out_stem}.pcd"), pcd)
        lbl["pcd"]["objs"] = new_objs
        lbl["pcd"]["name"] = f"pcd/{out_stem}.pcd"
        lbl["images"][0]["name"] = f"images/{out_stem}.png"
        with open(os.path.join(OUT_DIR, "labels", f"{out_stem}.json"), "w") as f:
            json.dump(lbl, f, indent=2)

    with open(os.path.join(OUT_DIR, "raw_audit_records.json"), "w") as f:
        json.dump(all_audit_records, f, indent=2)

    # Render contact sheets
    panel_dir = os.path.join(OUT_DIR, "review_panels")
    rng = np.random.default_rng(123)
    s_a1 = [a1_pool[i] for i in sorted(rng.choice(len(a1_pool), min(16, len(a1_pool)), replace=False))] if a1_pool else []
    s_b = [b_pool[i] for i in sorted(rng.choice(len(b_pool), min(16, len(b_pool)), replace=False))] if b_pool else []
    train_salvage = sorted(train_salvage_pool, key=lambda x: x["sort_bulge"], reverse=True)[:32]

    p_a2 = render_review_sheets(a2_items, "a2", panel_dir, K_640)
    p_tr = render_review_sheets(test_review_items, "test_review", panel_dir, K_640)
    p_sp = render_review_sheets(s_a1 + s_b, "spotcheck_a1_b", panel_dir, K_640)
    p_ts = render_review_sheets(train_salvage, "train_bulge_salvage", panel_dir, K_640)

    # Save panel index manifest for exact (stem, obj_id) mapping during review
    manifest = {
        "a2": [(x["out_stem"], x["obj_id"], x["split"]) for x in a2_items],
        "test_review": [(x["out_stem"], x["obj_id"], x["split"]) for x in test_review_items],
        "spotcheck_a1_b": [(x["out_stem"], x["obj_id"], x["split"]) for x in (s_a1 + s_b)],
        "train_bulge_salvage": [(x["out_stem"], x["obj_id"], x["split"]) for x in train_salvage],
        "sheets": {"a2": p_a2, "test_review": p_tr, "spotcheck_a1_b": p_sp, "train_bulge_salvage": p_ts},
    }
    with open(os.path.join(OUT_DIR, "review_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Print summary table
    summary_counts: Dict[str, Dict[str, int]] = {}
    for rec in all_audit_records:
        sp = rec["split"]
        tr = rec["label_tier"]
        summary_counts.setdefault(sp, {})
        summary_counts[sp][tr] = summary_counts[sp].get(tr, 0) + 1

    print("=== STEP 1 CURATED AUTO-LABELING SUMMARY ===")
    for sp in ["train", "val", "test_daylight", "test_dark99"]:
        c = summary_counts.get(sp, {})
        tot = sum(c.values())
        print(f"  {sp:14s} (total={tot:4d}): {c}")
    print(f"Review panels generated: a2={len(a2_items)} ({len(p_a2)} sheets), test_review={len(test_review_items)} ({len(p_tr)} sheets), spotcheck={len(s_a1)+len(s_b)} ({len(p_sp)} sheets), train_salvage={len(train_salvage)} ({len(p_ts)} sheets)")


if __name__ == "__main__":
    main()
