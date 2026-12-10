#!/usr/bin/env python3
"""Generate physics- and calibration-grounded v1.3 cotton-bale dataset on yunyi_4090.

Anchored on the real `camera_lidar_calib.json` from `clamp_agv_old_01_20261122_172448_003`
(scaled 1/3 to 640x360), covering 6 stratified conditions across 90 independent stacks
(450 frames: train=310, val=70, test=70, split strictly by stack_id).
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.geometry import (
    V13_PCD_DTYPE,
    compute_edt_anchor,
    normal_orient_toward_cam,
    pinhole_ray,
    transform_plane,
    write_v13_pcd,
)

REAL_CALIB_PATH = os.path.expanduser(
    "~/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003/calib/camera_lidar_calib.json"
)


def make_bale_axes(yaw: float, pitch: float, roll: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (u_axis, v_axis, n_cam) for a bale front face in camera coords (+X right, +Y down, +Z forward)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = Ry @ Rx @ Rz
    u_axis = R[:, 0]
    v_axis = R[:, 1]
    n_cam = normal_orient_toward_cam(-R[:, 2])
    return u_axis, v_axis, n_cam


def eval_bale_surface(
    bale: Dict, u_loc: np.ndarray, v_loc: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Evaluate 3D protrusion d (meters toward camera), point_label (1 or 0), and tear radius^2."""
    cond = bale["condition"]
    w, h = bale["w"], bale["h"]
    d = np.zeros_like(u_loc, dtype=np.float64)
    lbl = np.ones(u_loc.shape, dtype=np.int32)
    r2: Optional[np.ndarray] = None

    # Subtle natural pillowing on intact face (< 4 mm)
    u_n = u_loc / (0.5 * w + 1e-6)
    v_n = v_loc / (0.5 * h + 1e-6)
    d += 0.003 * np.clip(1.0 - 0.6 * (u_n ** 2 + v_n ** 2), 0.0, 1.0)

    if cond in ("protruding_bag", "torn_flat"):
        du = (u_loc - bale["tear_cu"]) / (bale["tear_ru"] + 1e-6)
        dv = (v_loc - bale["tear_cv"]) / (bale["tear_rv"] + 1e-6)
        r2 = du ** 2 + dv ** 2
        blob = np.power(np.clip(1.15 - 0.85 * r2, 0.0, 1.0), 0.6) * (r2 < 1.35)
        if cond == "protruding_bag":
            slope = bale.get("flap_slope_u", 0.0) * du * 0.35 * w
            prot = np.clip((bale["tear_amp"] + slope) * blob, 0.0, 0.22)
            d += prot
            lbl = np.where(prot > 0.020, 0, 1).astype(np.int32)
        else:
            # Identical visual tear/cotton cues exist, but 3D protrusion stays < 1.0 cm -> label remains 1
            d += 0.005 * blob
            lbl[:] = 1
    elif cond == "invalid_deformed":
        if bale["deform_mode"] == "v_fold":
            fold = bale["deform_amp"] * (np.abs(u_n - bale["fold_offset"]) - 0.35)
            d += fold
        else:
            d += bale["deform_amp"] * (
                0.55 * np.sin(3.4 * u_n + bale["fold_phase"]) * np.cos(2.8 * v_n)
                + 0.45 * np.cos(4.2 * v_n - u_n)
            )
        lbl = np.where(np.abs(d) > 0.035, 0, 1).astype(np.int32)

    return d, lbl, r2


def shade_bale_rgb(
    bale: Dict, u_loc: np.ndarray, v_loc: np.ndarray, d: np.ndarray, tear_r2: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute BGR uint8 color and LiDAR intensity for bale surface."""
    w, h = bale["w"], bale["h"]
    base_bgr = np.array(bale["base_bgr"], dtype=np.float32)
    u_n = u_loc / (0.5 * w + 1e-6)
    v_n = v_loc / (0.5 * h + 1e-6)
    lighting = 0.88 + 0.14 * (-0.3 * u_n - 0.5 * v_n)
    weave = 4.0 * np.sin(85.0 * u_loc) * np.sin(85.0 * v_loc)
    col = base_bgr[None, None, :] * lighting[..., None] + weave[..., None]
    inten = np.full(u_loc.shape, bale["base_intensity"], dtype=np.float32)

    for su in bale["strap_u"]:
        strap = np.abs(u_loc - su) < 0.018
        col[strap] = col[strap] * 0.35 + np.array([25, 25, 28], dtype=np.float32)
        inten[strap] = 24.0
    for sv in bale["strap_v"]:
        strap = np.abs(v_loc - sv) < 0.016
        col[strap] = col[strap] * 0.35 + np.array([25, 25, 28], dtype=np.float32)
        inten[strap] = 24.0

    edge_dist = np.minimum(0.5 * w - np.abs(u_loc), 0.5 * h - np.abs(v_loc))
    edge_shade = np.clip(edge_dist / 0.04, 0.65, 1.0)
    col *= edge_shade[..., None]

    cond = bale["condition"]
    if cond in ("protruding_bag", "torn_flat") and tear_r2 is not None:
        inner_fluff = tear_r2 < 0.72
        rim_flap = (tear_r2 >= 0.72) & (tear_r2 < 1.22)
        fluff_noise = 16.0 * np.sin(55.0 * u_loc) * np.cos(55.0 * v_loc)
        col[inner_fluff] = np.clip(
            np.array([228.0, 232.0, 236.0], dtype=np.float32) + fluff_noise[inner_fluff, None],
            180.0,
            252.0,
        )
        inten[inner_fluff] = 92.0 + 10.0 * np.sin(40.0 * u_loc[inner_fluff])
        col[rim_flap] = col[rim_flap] * 0.72 + np.array([35.0, 42.0, 45.0], dtype=np.float32)
        inten[rim_flap] = 58.0
    elif cond == "invalid_deformed":
        crease = np.clip(np.abs(d) * 2.5, 0.0, 0.5)
        col = col * (1.0 - crease[..., None]) + np.array([190, 195, 200], dtype=np.float32) * (crease[..., None] * 0.7)
        inten = inten + 25.0 * crease

    return np.clip(col, 0, 255).astype(np.uint8), inten


def build_stack_layout(stack_id: int, rng: np.random.Generator) -> Dict:
    """Create canonical stack of bales (sparse 40% vs dense 60%) with assigned conditions."""
    is_sparse = (stack_id % 5) < 2  # 40% sparse
    if is_sparse:
        n_bales = int(rng.integers(1, 5))
        cols = n_bales if n_bales <= 2 else 2
        rows = math.ceil(n_bales / cols)
        base_z = float(rng.uniform(1.85, 4.4))
    else:
        n_bales = int(rng.integers(5, 9))
        cols = int(rng.choice([3, 4]))
        rows = 2
        base_z = float(rng.uniform(2.8, 5.4))

    cond_choices = ["normal", "protruding_bag", "torn_flat", "tilted", "sparse_occluded", "invalid_deformed"]
    cond_probs = [0.28, 0.24, 0.16, 0.14, 0.11, 0.07]

    bales = []
    cell_w, cell_h = 0.94, 0.78
    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= n_bales:
                break
            idx += 1
            cond = str(rng.choice(cond_choices, p=cond_probs))
            w = float(rng.uniform(0.76, 0.96))
            h = float(rng.uniform(0.65, 0.84))
            cx = (c - 0.5 * (cols - 1)) * cell_w + float(rng.uniform(-0.04, 0.04))
            cy = (0.5 * (rows - 1) - r) * cell_h + float(rng.uniform(-0.02, 0.02))
            cz = base_z + float(rng.uniform(-0.12, 0.12))

            if cond == "tilted":
                sign = 1.0 if rng.random() > 0.5 else -1.0
                yaw = sign * float(rng.uniform(math.radians(9.5), math.radians(24.0)))
                pitch = float(rng.uniform(math.radians(-11.5), math.radians(11.5)))
                roll = float(rng.uniform(math.radians(-6.0), math.radians(6.0)))
            elif cond == "sparse_occluded" and rng.random() < 0.55:
                # Half of sparse/occluded bales also carry genuine tilt so RGB perspective disambiguates collinear LiDAR
                sign = 1.0 if rng.random() > 0.5 else -1.0
                yaw = sign * float(rng.uniform(math.radians(7.0), math.radians(18.0)))
                pitch = float(rng.uniform(math.radians(-10.0), math.radians(10.0)))
                roll = float(rng.uniform(math.radians(-5.0), math.radians(5.0)))
            else:
                yaw = float(rng.uniform(math.radians(-5.0), math.radians(5.0)))
                pitch = float(rng.uniform(math.radians(-3.0), math.radians(3.0)))
                roll = float(rng.uniform(math.radians(-2.5), math.radians(2.5)))

            is_cyan = rng.random() > 0.45
            base_bgr = (
                [float(rng.uniform(165, 205)), float(rng.uniform(165, 200)), float(rng.uniform(100, 135))]
                if is_cyan
                else [float(rng.uniform(175, 225)), float(rng.uniform(95, 135)), float(rng.uniform(55, 85))]
            )
            bale = {
                "center_stack": np.array([cx, cy, cz], dtype=np.float64),
                "w": w,
                "h": h,
                "depth": 0.84,
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "condition": cond,
                "valid": 0 if cond == "invalid_deformed" else 1,
                "base_bgr": base_bgr,
                "base_intensity": float(rng.uniform(38.0, 62.0)),
                "strap_u": [float(rng.uniform(-0.28, -0.18)) * w, float(rng.uniform(0.18, 0.28)) * w],
                "strap_v": [0.0] if rng.random() > 0.5 else [],
                "tear_cu": float(rng.uniform(-0.18, 0.18)) * w,
                "tear_cv": float(rng.uniform(-0.16, 0.16)) * h,
                "tear_ru": float(rng.uniform(0.35, 0.52)) * w,
                "tear_rv": float(rng.uniform(0.35, 0.52)) * h,
                "tear_amp": float(rng.uniform(0.065, 0.185)),
                "flap_slope_u": float(rng.uniform(-0.18, 0.18)),
                "occ_mode": "clamp_arm" if rng.random() < 0.55 else "collinear_scan",
                "occ_side": "left" if rng.random() < 0.5 else "right",
                "occ_frac": float(rng.uniform(0.32, 0.50)),
                "deform_mode": "v_fold" if rng.random() < 0.55 else "rumple",
                "deform_amp": float(rng.uniform(0.22, 0.34)),
                "fold_offset": float(rng.uniform(-0.18, 0.18)),
                "fold_phase": float(rng.uniform(0.0, 6.28)),
                "edge_leak": bool(rng.random() < 0.22),
            }
            bales.append(bale)
    return {
        "stack_id": stack_id,
        "is_sparse": is_sparse,
        "floor_y": 0.5 * rows * cell_h + 0.18,
        "wall_z": base_z + float(rng.uniform(3.2, 7.5)),
        "bales": bales,
    }


def render_frame(
    frame_idx: int,
    stack: Dict,
    K: np.ndarray,
    W: int,
    H: int,
    T_l2c: np.ndarray,
    T_c2l: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Render one frame (RGB 640x360, inst_mask uint8, PCD structured array, v1.3 label dict)."""
    dx = float(rng.uniform(-0.42, 0.42))
    dy = float(rng.uniform(-0.14, 0.14))
    dz = float(rng.uniform(-0.32, 0.32))
    cam_yaw = float(rng.uniform(math.radians(-7.5), math.radians(7.5)))
    cam_pitch = float(rng.uniform(math.radians(-3.0), math.radians(3.0)))
    cy, sy = math.cos(cam_yaw), math.sin(cam_yaw)
    cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
    R_view = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])

    floor_y = stack["floor_y"] + dy
    wall_z = stack["wall_z"] + dz

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rx_all = (uu - K[0, 2]) / K[0, 0]
    ry_all = (vv - K[1, 2]) / K[1, 1]
    rz_all = np.ones_like(rx_all)

    t_wall = np.full((H, W), wall_z, dtype=np.float64)
    is_floor = ry_all > 0.03
    t_floor = np.where(is_floor, floor_y / np.where(is_floor, ry_all, 1.0), 1e6)
    use_floor = (t_floor > 0.3) & (t_floor < t_wall)
    z_buf = np.where(use_floor, t_floor, t_wall)

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    floor_tex = 112.0 + 8.0 * np.sin(10.0 * rx_all * np.clip(t_floor, 0, 15))
    wall_tex = 158.0 - 12.0 * ry_all
    bg_gray = np.where(use_floor, floor_tex, wall_tex)
    rgb[..., 0] = np.clip(bg_gray - 4, 40, 210).astype(np.uint8)
    rgb[..., 1] = np.clip(bg_gray, 40, 210).astype(np.uint8)
    rgb[..., 2] = np.clip(bg_gray + 4, 40, 210).astype(np.uint8)
    inst_mask = np.zeros((H, W), dtype=np.uint8)

    cam_bales = []
    clamp_occluders = []
    for b in stack["bales"]:
        c_cam = R_view @ (b["center_stack"] + np.array([dx, dy, dz]))
        if c_cam[2] < 1.35 or c_cam[2] > 6.8:
            continue
        u_ax, v_ax, n_cam = make_bale_axes(b["yaw"] + cam_yaw, b["pitch"] + cam_pitch, b["roll"])
        n_cam = normal_orient_toward_cam(n_cam)
        if abs(n_cam[2]) < 0.35:
            continue
        b_copy = dict(b)
        b_copy["c_cam"] = c_cam
        b_copy["u_ax"] = u_ax
        b_copy["v_ax"] = v_ax
        b_copy["n_cam"] = n_cam
        u_ctr = K[0, 0] * (c_cam[0] / c_cam[2]) + K[0, 2]
        v_ctr = K[1, 1] * (c_cam[1] / c_cam[2]) + K[1, 2]
        if u_ctr < -30 or u_ctr >= W + 30 or v_ctr < -20 or v_ctr >= H + 20:
            continue
        cam_bales.append(b_copy)

    raw_id_map = np.zeros((H, W), dtype=np.int32)
    for b_idx, b in enumerate(cam_bales):
        c_cam, u_ax, v_ax, n_cam = b["c_cam"], b["u_ax"], b["v_ax"], b["n_cam"]
        hw, hh, bd = 0.5 * b["w"], 0.5 * b["h"], b["depth"]
        corners_front = [
            c_cam - hw * u_ax - hh * v_ax,
            c_cam + hw * u_ax - hh * v_ax,
            c_cam + hw * u_ax + hh * v_ax,
            c_cam - hw * u_ax + hh * v_ax,
        ]
        corners_back = [p - bd * n_cam for p in corners_front]
        all_c = np.array(corners_front + corners_back)
        if np.any(all_c[:, 2] <= 0.2):
            continue
        us = K[0, 0] * (all_c[:, 0] / all_c[:, 2]) + K[0, 2]
        vs = K[1, 1] * (all_c[:, 1] / all_c[:, 2]) + K[1, 2]
        u0 = max(0, int(math.floor(us.min())) - 4)
        u1 = min(W, int(math.ceil(us.max())) + 5)
        v0 = max(0, int(math.floor(vs.min())) - 4)
        v1 = min(H, int(math.ceil(vs.max())) + 5)
        if u1 <= u0 or v1 <= v0:
            continue

        rx = rx_all[v0:v1, u0:u1]
        ry = ry_all[v0:v1, u0:u1]
        rz = rz_all[v0:v1, u0:u1]
        denom = n_cam[0] * rx + n_cam[1] * ry + n_cam[2] * rz
        valid_den = denom < -0.05
        nc = float(np.dot(n_cam, c_cam))
        t_plane = np.where(valid_den, nc / np.where(valid_den, denom, -1.0), 1e6)

        px = t_plane * rx - c_cam[0]
        py = t_plane * ry - c_cam[1]
        pz = t_plane * rz - c_cam[2]
        u_loc = px * u_ax[0] + py * u_ax[1] + pz * u_ax[2]
        v_loc = px * v_ax[0] + py * v_ax[1] + pz * v_ax[2]
        on_front = valid_den & (np.abs(u_loc) <= hw) & (np.abs(v_loc) <= hh) & (t_plane > 0.3)

        if np.any(on_front):
            d_surf, _, tear_r2 = eval_bale_surface(b, u_loc, v_loc)
            t_surf = np.where(on_front, (nc + d_surf) / np.where(valid_den, denom, -1.0), 1e6)
            closer = on_front & (t_surf < z_buf[v0:v1, u0:u1])
            if np.any(closer):
                col_b, _ = shade_bale_rgb(b, u_loc, v_loc, d_surf, tear_r2)
                z_buf[v0:v1, u0:u1][closer] = t_surf[closer]
                rgb[v0:v1, u0:u1][closer] = col_b[closer]
                raw_id_map[v0:v1, u0:u1][closer] = b_idx + 1

        side_quads = [
            (c_cam + hw * u_ax, u_ax, v_ax, hh, bd),
            (c_cam - hw * u_ax, -u_ax, v_ax, hh, bd),
            (c_cam - hh * v_ax, -v_ax, u_ax, hw, bd),
            (c_cam + hh * v_ax, v_ax, u_ax, hw, bd),
        ]
        for s_ctr_front, s_n, s_t1, half_t1, depth_s in side_quads:
            s_ctr = s_ctr_front - 0.5 * depth_s * n_cam
            s_den = s_n[0] * rx + s_n[1] * ry + s_n[2] * rz
            s_vis = s_den < -0.05
            if not np.any(s_vis):
                continue
            s_nc = float(np.dot(s_n, s_ctr))
            t_s = np.where(s_vis, s_nc / np.where(s_vis, s_den, -1.0), 1e6)
            sp_x = t_s * rx - s_ctr[0]
            sp_y = t_s * ry - s_ctr[1]
            sp_z = t_s * rz - s_ctr[2]
            loc1 = sp_x * s_t1[0] + sp_y * s_t1[1] + sp_z * s_t1[2]
            loc2 = -(sp_x * n_cam[0] + sp_y * n_cam[1] + sp_z * n_cam[2])
            on_s = s_vis & (np.abs(loc1) <= half_t1) & (np.abs(loc2) <= 0.5 * depth_s) & (t_s > 0.3)
            closer_s = on_s & (t_s < z_buf[v0:v1, u0:u1])
            if np.any(closer_s):
                side_col = np.clip(np.array(b["base_bgr"], dtype=np.float32) * 0.62, 20, 220).astype(np.uint8)
                z_buf[v0:v1, u0:u1][closer_s] = t_s[closer_s]
                rgb[v0:v1, u0:u1][closer_s] = side_col
                raw_id_map[v0:v1, u0:u1][closer_s] = 0

        if b["condition"] == "sparse_occluded" and b["occ_mode"] == "clamp_arm":
            arm_z = float(c_cam[2]) - 0.32
            arm_w = b["w"] * b["occ_frac"]
            shift = -0.5 * b["w"] + 0.5 * arm_w if b["occ_side"] == "left" else 0.5 * b["w"] - 0.5 * arm_w
            arm_c = c_cam + shift * u_ax - 0.32 * n_cam
            arm_c[2] = arm_z
            ax_min = arm_c[0] - 0.52 * arm_w
            ax_max = arm_c[0] + 0.52 * arm_w
            ay_min = arm_c[1] - 0.65 * b["h"]
            ay_max = arm_c[1] + 0.65 * b["h"]
            px_arm = arm_z * rx
            py_arm = arm_z * ry
            on_arm = (px_arm >= ax_min) & (px_arm <= ax_max) & (py_arm >= ay_min) & (py_arm <= ay_max)
            closer_arm = on_arm & (arm_z < z_buf[v0:v1, u0:u1])
            if np.any(closer_arm):
                z_buf[v0:v1, u0:u1][closer_arm] = arm_z
                rgb[v0:v1, u0:u1][closer_arm] = np.array([58, 62, 68], dtype=np.uint8)
                raw_id_map[v0:v1, u0:u1][closer_arm] = 0
                clamp_occluders.append((ax_min, ax_max, ay_min, ay_max, arm_z))

    surviving = []
    for b_idx, b in enumerate(cam_bales):
        m = raw_id_map == (b_idx + 1)
        if int(np.sum(m)) < 180:
            continue
        new_id = len(surviving)
        inst_mask[m] = new_id + 1
        b["final_id"] = new_id
        surviving.append(b)

    # Structured RSAIRY-like multi-beam LiDAR scan
    n_elev, n_azim = 72, 320
    elevs = np.linspace(math.radians(-22.0), math.radians(22.0), n_elev)
    azims = np.linspace(math.radians(-46.0), math.radians(46.0), n_azim)
    ee, aa = np.meshgrid(elevs, azims, indexing="ij")
    dx_c = np.cos(ee) * np.sin(aa)
    dy_c = -np.sin(ee)
    dz_c = np.cos(ee) * np.cos(aa)
    dirs_cam = np.stack([dx_c.ravel(), dy_c.ravel(), dz_c.ravel()], axis=-1)
    ray_elev_idx = np.repeat(np.arange(n_elev), n_azim)
    O_c = T_l2c[:3, 3]

    ray_den_floor = dirs_cam[:, 1]
    hit_floor = ray_den_floor > 0.03
    t_hit = np.where(
        hit_floor,
        (floor_y - O_c[1]) / np.where(hit_floor, ray_den_floor, 1.0),
        1e6,
    )
    t_wall_r = (wall_z - O_c[2]) / np.maximum(dirs_cam[:, 2], 0.1)
    t_hit = np.where((t_hit > 0.3) & (t_hit < t_wall_r), t_hit, t_wall_r)
    hit_type = np.full(len(dirs_cam), -1, dtype=np.int32)
    hit_lbl = np.full(len(dirs_cam), -1, dtype=np.int32)
    hit_inten = np.where(t_hit < t_wall_r - 0.1, 28.0, 36.0).astype(np.float32)

    # First resolve all solid bale front faces and side/bottom faces (blocking X-ray back-wall rays)
    collinear_bales = []
    for b_idx, b in enumerate(surviving):
        c_cam, u_ax, v_ax, n_cam = b["c_cam"], b["u_ax"], b["v_ax"], b["n_cam"]
        hw, hh, bd = 0.5 * b["w"], 0.5 * b["h"], b["depth"]
        den = dirs_cam @ n_cam
        vis = den < -0.05
        num = float(np.dot(n_cam, c_cam - O_c))
        t_pl = np.where(vis, num / np.where(vis, den, -1.0), 1e6)
        p_pl = O_c[None, :] + t_pl[:, None] * dirs_cam - c_cam[None, :]
        u_l = p_pl @ u_ax
        v_l = p_pl @ v_ax
        on_b = vis & (np.abs(u_l) <= hw) & (np.abs(v_l) <= hh) & (t_pl > 0.3)
        if np.any(on_b):
            idx_on = np.nonzero(on_b)[0]
            d_s, _, _ = eval_bale_surface(b, u_l[idx_on], v_l[idx_on])
            t_s = (num + d_s) / den[idx_on]
            closer_m = t_s < t_hit[idx_on]
            if np.any(closer_m):
                idx_c = idx_on[closer_m]
                if b["condition"] == "sparse_occluded" and b["occ_mode"] == "collinear_scan":
                    collinear_bales.append((b_idx, idx_c))
                elif b["condition"] == "invalid_deformed" and b["deform_mode"] == "v_fold" and rng.random() < 0.25:
                    t_hit[idx_c[4:]] = 1e6
                    idx_c = idx_c[:4]

                d_c, lbl_c, tr2_c = eval_bale_surface(b, u_l[idx_c], v_l[idx_c])
                t_hit[idx_c] = (num + d_c) / den[idx_c]
                hit_type[idx_c] = b_idx
                hit_lbl[idx_c] = lbl_c
                inten_c = np.full(len(idx_c), b["base_intensity"], dtype=np.float32)
                if tr2_c is not None:
                    inten_c[tr2_c < 0.72] = 92.0
                hit_inten[idx_c] = inten_c

        # Also intersect solid side/bottom/top faces of bale box so underside rays do not teleport to 6m wall
        side_quads = [
            (c_cam + hw * u_ax, u_ax, v_ax, hh, bd),
            (c_cam - hw * u_ax, -u_ax, v_ax, hh, bd),
            (c_cam - hh * v_ax, -v_ax, u_ax, hw, bd),
            (c_cam + hh * v_ax, v_ax, u_ax, hw, bd),
        ]
        for s_ctr_front, s_n, s_t1, half_t1, depth_s in side_quads:
            s_ctr = s_ctr_front - 0.5 * depth_s * n_cam
            s_den = dirs_cam @ s_n
            s_vis = s_den < -0.05
            if not np.any(s_vis):
                continue
            s_num = float(np.dot(s_n, s_ctr - O_c))
            t_s = np.where(s_vis, s_num / np.where(s_vis, s_den, -1.0), 1e6)
            p_s = O_c[None, :] + t_s[:, None] * dirs_cam - s_ctr[None, :]
            loc1 = p_s @ s_t1
            loc2 = -(p_s @ n_cam)
            on_s = s_vis & (np.abs(loc1) <= half_t1) & (np.abs(loc2) <= 0.5 * depth_s) & (t_s > 0.3)
            closer_s = on_s & (t_s < t_hit)
            if np.any(closer_s):
                t_hit[closer_s] = t_s[closer_s]
                hit_type[closer_s] = -1
                hit_lbl[closer_s] = -1
                hit_inten[closer_s] = 28.0

    for ax_min, ax_max, ay_min, ay_max, arm_z in clamp_occluders:
        t_arm = (arm_z - O_c[2]) / np.maximum(dirs_cam[:, 2], 0.1)
        p_arm = O_c[None, :] + t_arm[:, None] * dirs_cam
        on_arm = (t_arm > 0.3) & (p_arm[:, 0] >= ax_min) & (p_arm[:, 0] <= ax_max) & (p_arm[:, 1] >= ay_min) & (p_arm[:, 1] <= ay_max)
        closer_a = on_arm & (t_arm < t_hit)
        t_hit[closer_a] = t_arm[closer_a]
        hit_type[closer_a] = -1
        hit_lbl[closer_a] = -1
        hit_inten[closer_a] = 22.0

    # Apply collinear scanline dropout cleanly AFTER occlusion & side-box blocking,
    # also dropping any stray rays projecting inside the bale's 2D mask outside the kept elevation strip.
    if collinear_bales:
        u_pre = np.round(K[0, 0] * ((O_c[0] + t_hit * dirs_cam[:, 0]) / np.maximum(0.1, O_c[2] + t_hit * dirs_cam[:, 2])) + K[0, 2]).astype(np.int32)
        v_pre = np.round(K[1, 1] * ((O_c[1] + t_hit * dirs_cam[:, 1]) / np.maximum(0.1, O_c[2] + t_hit * dirs_cam[:, 2])) + K[1, 2]).astype(np.int32)
        in_pre = (t_hit < 20.0) & (u_pre >= 0) & (u_pre < W) & (v_pre >= 0) & (v_pre < H)
        mask_pre = np.zeros(len(dirs_cam), dtype=np.int32)
        mask_pre[in_pre] = inst_mask[v_pre[in_pre], u_pre[in_pre]]
        for b_idx, idx_c in collinear_bales:
            rows_b = ray_elev_idx[idx_c]
            mid_row = int(np.median(rows_b))
            half_band = 0 if np.sum(np.abs(rows_b - mid_row) <= 0) >= 15 else 1
            keep_on_bale = np.abs(rows_b - mid_row) <= half_band
            # Drop all rays on this bale AND any parallax rays inside its mask outside the kept scanline band
            proj_in_mask = (mask_pre == (b_idx + 1)) & (np.abs(ray_elev_idx - mid_row) > half_band)
            drop_b = idx_c[~keep_on_bale]
            t_hit[drop_b] = 1e6
            t_hit[proj_in_mask] = 1e6
            hit_type[proj_in_mask] = -1
            hit_lbl[proj_in_mask] = -1

    for b_idx, b in enumerate(surviving):
        if not b["edge_leak"] or b["condition"] == "sparse_occluded":
            continue
        m_b = np.nonzero(hit_type == b_idx)[0]
        if len(m_b) < 20:
            continue
        n_leak = max(2, int(0.05 * len(m_b)))
        leak_idx = rng.choice(m_b, size=n_leak, replace=False)
        t_hit[leak_idx] = rng.uniform(7.5, 14.0, size=n_leak)
        hit_type[leak_idx] = -1
        hit_lbl[leak_idx] = -1
        hit_inten[leak_idx] = 30.0

    valid_rays = (t_hit > 0.35) & (t_hit < 20.0)
    dirs_v = dirs_cam[valid_rays]
    t_v = t_hit[valid_rays] + rng.normal(0.0, 0.008, size=int(np.sum(valid_rays)))
    pts_cam = O_c[None, :] + t_v[:, None] * dirs_v

    u_p = np.round(K[0, 0] * (pts_cam[:, 0] / pts_cam[:, 2]) + K[0, 2]).astype(np.int32)
    v_p = np.round(K[1, 1] * (pts_cam[:, 1] / pts_cam[:, 2]) + K[1, 2]).astype(np.int32)
    in_img = (u_p >= 0) & (u_p < W) & (v_p >= 0) & (v_p < H)
    mask_val = np.zeros(len(pts_cam), dtype=np.int32)
    mask_val[in_img] = inst_mask[v_p[in_img], u_p[in_img]]

    ht_v = hit_type[valid_rays]
    hl_v = hit_lbl[valid_rays]
    hi_v = np.clip(hit_inten[valid_rays] + rng.normal(0.0, 3.0, size=len(ht_v)), 5.0, 120.0)

    pt_inst_id = np.where((ht_v >= 0) & (mask_val == ht_v + 1), ht_v, -1).astype(np.int32)
    pt_label = np.where(pt_inst_id >= 0, hl_v, -1).astype(np.int32)

    R_c2l, t_c2l = T_c2l[:3, :3], T_c2l[:3, 3]
    pts_lidar = pts_cam @ R_c2l.T + t_c2l[None, :]

    pcd_arr = np.empty(len(pts_lidar), dtype=V13_PCD_DTYPE)
    pcd_arr["x"] = pts_lidar[:, 0].astype(np.float32)
    pcd_arr["y"] = pts_lidar[:, 1].astype(np.float32)
    pcd_arr["z"] = pts_lidar[:, 2].astype(np.float32)
    pcd_arr["intensity"] = hi_v.astype(np.float32)
    pcd_arr["point_label"] = pt_label
    pcd_arr["point_instance_id"] = pt_inst_id

    pcd_objs = []
    img_objs = []
    for b_idx, b in enumerate(surviving):
        m_mask = inst_mask == (b_idx + 1)
        u_c, v_c, _ = compute_edt_anchor(m_mask)
        r_c = pinhole_ray(u_c, v_c, K)
        n_cam, c_cam = b["n_cam"], b["c_cam"]
        z_c_gt = float(np.dot(n_cam, c_cam) / np.dot(n_cam, r_c))
        pc_cam_gt = z_c_gt * r_c

        n_lidar_gt, pc_lidar_gt = transform_plane(n_cam, pc_cam_gt, T_c2l)
        if n_lidar_gt[2] > 0:
            n_lidar_gt = -n_lidar_gt

        contours, _ = cv2.findContours(m_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = max(contours, key=cv2.contourArea).reshape(-1, 2).tolist() if contours else []

        n_pts_bale = int(np.sum(pt_inst_id == b_idx))
        valid_flag = int(b["valid"])
        if n_pts_bale < 6 and b["condition"] == "invalid_deformed":
            valid_flag = 0

        pcd_objs.append({
            "id": b_idx,
            "plane_normal": [round(float(x), 7) for x in n_lidar_gt],
            "depth_point": [round(float(x), 7) for x in pc_lidar_gt],
            "plane_size": [round(float(b["w"]), 4), round(float(b["h"]), 4)],
            "valid": valid_flag,
            "anchor_2d": [round(float(u_c), 2), round(float(v_c), 2)],
            "depth_cam_gt": round(float(z_c_gt), 6),
            "condition": b["condition"],
            "num_points": n_pts_bale,
        })
        img_objs.append({"id": b_idx, "mask": poly})

    label_dict = {
        "schema_version": "v1.3_synth",
        "coordinate_frame": "front_lidar",
        "frame_index": frame_idx,
        "stack_id": stack["stack_id"],
        "is_sparse_scene": stack["is_sparse"],
        "pcd": {"name": f"frame_{frame_idx:06d}.pcd", "objs": pcd_objs},
        "images": [{"name": f"frame_{frame_idx:06d}.png", "objs": img_objs}],
    }
    return rgb, inst_mask, pcd_arr, label_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "data/bale_v13_synth"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    with open(REAL_CALIB_PATH) as f:
        real_calib = json.load(f)

    scale = 1.0 / 3.0
    W, H = 640, 360
    K_real = np.array(real_calib["camera"]["cam_K"], dtype=np.float64)
    K = K_real.copy()
    K[0, :] *= scale
    K[1, :] *= scale
    T_l2c = np.array(real_calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)
    T_c2l = np.array(real_calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)

    for sub in ["calib", "images", "masks", "pcd", "labels"]:
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

    synth_calib = json.loads(json.dumps(real_calib))
    synth_calib["schema_version"] = "v1.3_synth_calib"
    synth_calib["camera"]["width"] = W
    synth_calib["camera"]["height"] = H
    synth_calib["camera"]["cam_K"] = K.tolist()
    with open(os.path.join(args.out_dir, "calib/camera_lidar_calib.json"), "w") as f:
        json.dump(synth_calib, f, indent=2)

    splits = {"train": [], "val": [], "test": []}
    frame_idx = 0
    cond_counts: Dict[str, int] = {}
    sparse_frames = 0
    total_instances = 0

    for stack_id in range(90):
        stack = build_stack_layout(stack_id, rng)
        if stack_id < 62:
            split_name = "train"
        elif stack_id < 76:
            split_name = "val"
        else:
            split_name = "test"

        for _ in range(5):
            rgb, inst_mask, pcd_arr, label_dict = render_frame(
                frame_idx, stack, K, W, H, T_l2c, T_c2l, rng
            )
            stem = f"frame_{frame_idx:06d}"
            cv2.imwrite(os.path.join(args.out_dir, "images", f"{stem}.png"), rgb)
            cv2.imwrite(os.path.join(args.out_dir, "masks", f"{stem}_inst.png"), inst_mask)
            write_v13_pcd(os.path.join(args.out_dir, "pcd", f"{stem}.pcd"), pcd_arr)
            with open(os.path.join(args.out_dir, "labels", f"{stem}.json"), "w") as f:
                json.dump(label_dict, f)

            splits[split_name].append(stem)
            if stack["is_sparse"]:
                sparse_frames += 1
            for obj in label_dict["pcd"]["objs"]:
                total_instances += 1
                c = obj["condition"]
                cond_counts[c] = cond_counts.get(c, 0) + 1
            frame_idx += 1

    with open(os.path.join(args.out_dir, "splits.json"), "w") as f:
        json.dump(splits, f, indent=2)

    summary = {
        "total_frames": frame_idx,
        "splits": {k: len(v) for k, v in splits.items()},
        "sparse_frames": sparse_frames,
        "sparse_ratio": round(sparse_frames / frame_idx, 4),
        "total_instances": total_instances,
        "condition_counts": cond_counts,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
