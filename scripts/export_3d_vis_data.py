#!/usr/bin/env python3
"""Export 6 interactive 3D case payloads (4 synthetic test + 2 real-vehicle) to results/vis_3d_cases.json."""

import base64
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.dataset import BaleFrameDataset, collate_frame_batch
from src.geometry import project_points_to_image, read_v13_pcd
from src.models.ransac_baselines import ransac_3d_plane
from scripts.train import build_model, move_batch_to_device

REAL_EPISODE_DIR = os.path.expanduser(
    "~/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003"
)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def cam_vec_to_vis(v_cam: np.ndarray, R_fr: np.ndarray) -> np.ndarray:
    """Rotate directional vector (such as normal) into right-handed display frame (+X right, +Y up, +Z toward cam)."""
    v_fr = R_fr @ np.asarray(v_cam, dtype=np.float64)
    v_vis = np.array([v_fr[0], -v_fr[1], -v_fr[2]], dtype=np.float64)
    return _normalize(v_vis)


def cam_pts_to_vis(pts_cam: np.ndarray, pc_origin: np.ndarray, R_fr: np.ndarray) -> np.ndarray:
    """Transform Nx3 (or 3,) camera points into centered right-handed display frame."""
    arr = np.asarray(pts_cam, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    p_fr = (arr - pc_origin[None, :]) @ R_fr.T
    p_vis = np.stack([p_fr[:, 0], -p_fr[:, 1], -p_fr[:, 2]], axis=-1)
    return p_vis[0] if single else p_vis


def make_plane_record(
    pc_cam: np.ndarray,
    n_cam: np.ndarray,
    pc_origin: np.ndarray,
    R_fr: np.ndarray,
    half_w: float,
    half_h: float,
) -> Dict:
    """Build 3D plane patch descriptor in right-handed display frame."""
    n_vis = cam_vec_to_vis(n_cam, R_fr)
    # Enforce camera-facing (+Z) orientation and unit length
    if n_vis[2] < 0.0:
        n_vis = -n_vis
    assert abs(float(np.linalg.norm(n_vis)) - 1.0) < 1e-4
    assert n_vis[2] > 0.0, f"Expected n_vis[2] > 0, got {n_vis}"

    c_vis = cam_pts_to_vis(pc_cam, pc_origin, R_fr)
    c_norm = float(np.linalg.norm(c_vis))
    clamped = False
    if c_norm > 1.5:
        c_vis = c_vis * (1.0 / c_norm)
        clamped = True

    ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n_vis, ref_up))) > 0.95:
        ref_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_vis = _normalize(np.cross(ref_up, n_vis))
    v_vis = _normalize(np.cross(n_vis, u_vis))

    return {
        "center": [round(float(x), 5) for x in c_vis],
        "normal": [round(float(x), 5) for x in n_vis],
        "u_axis": [round(float(x), 5) for x in u_vis],
        "v_axis": [round(float(x), 5) for x in v_vis],
        "half_w": round(float(half_w), 4),
        "half_h": round(float(half_h), 4),
        "center_clamped": clamped,
    }


def compute_plane_span(pts_vis: np.ndarray, fg_mask: np.ndarray) -> Tuple[float, float]:
    fg = pts_vis[fg_mask]
    if len(fg) >= 10:
        hw = 0.5 * float(np.percentile(fg[:, 0], 95) - np.percentile(fg[:, 0], 5)) * 1.08
        hh = 0.5 * float(np.percentile(fg[:, 1], 95) - np.percentile(fg[:, 1], 5)) * 1.08
    else:
        hw, hh = 0.45, 0.36
    return float(np.clip(hw, 0.34, 0.56)), float(np.clip(hh, 0.30, 0.48))


def encode_rgb_crop(
    img_bgr: np.ndarray,
    inst_mask_ds: np.ndarray,
    oid: int,
    anchor_ds: np.ndarray,
    ds_wh: Tuple[int, int],
    target_width: int = 420,
    pad_ds: int = 28,
) -> str:
    """Crop instance from full-res (or 640x360) BGR image, draw cyan contour + white anchor, return PNG b64."""
    ih, iw = img_bgr.shape[:2]
    dw, dh = ds_wh
    sx = float(iw) / float(dw)
    sy = float(ih) / float(dh)

    mask_bool = inst_mask_ds == (oid + 1)
    ys, xs = np.nonzero(mask_bool)
    x0_d = max(0, int(xs.min()) - pad_ds)
    x1_d = min(dw, int(xs.max()) + pad_ds + 1)
    y0_d = max(0, int(ys.min()) - pad_ds)
    y1_d = min(dh, int(ys.max()) + pad_ds + 1)

    x0 = max(0, int(round(x0_d * sx)))
    x1 = min(iw, int(round(x1_d * sx)))
    y0 = max(0, int(round(y0_d * sy)))
    y1 = min(ih, int(round(y1_d * sy)))

    crop_bgr = img_bgr[y0:y1, x0:x1].copy()
    ch, cw = crop_bgr.shape[:2]
    scale_out = float(target_width) / float(max(1, cw))
    out_w = max(120, int(round(cw * scale_out)))
    out_h = max(90, int(round(ch * scale_out)))

    interp = cv2.INTER_AREA if scale_out < 1.0 else cv2.INTER_LINEAR
    crop_out = cv2.resize(crop_bgr, (out_w, out_h), interpolation=interp)

    # Align binary mask contour to final output crop size
    mask_crop_d = mask_bool[y0_d:y1_d, x0_d:x1_d].astype(np.uint8)
    mask_out = cv2.resize(mask_crop_d, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(mask_out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop_out, cnts, -1, (255, 255, 0), thickness=2, lineType=cv2.LINE_AA)

    uc_out = int(round((float(anchor_ds[0]) * sx - x0) * scale_out))
    vc_out = int(round((float(anchor_ds[1]) * sy - y0) * scale_out))
    uc_out = int(np.clip(uc_out, 6, out_w - 7))
    vc_out = int(np.clip(vc_out, 6, out_h - 7))
    cv2.circle(crop_out, (uc_out, vc_out), 6, (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(crop_out, (uc_out, vc_out), 4, (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", crop_out)
    assert ok, "PNG encode failed"
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def extract_full_mask_pcd(ds: BaleFrameDataset, stem: str, oid: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read frame PCD & mask directly to recover full mask-projected camera points and semantic labels."""
    msk_path = os.path.join(ds.data_dir, "masks", f"{stem}_inst.png")
    pcd_path = os.path.join(ds.data_dir, "pcd", f"{stem}.pcd")
    inst_mask = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
    if (inst_mask.shape[1], inst_mask.shape[0]) != (ds.W, ds.H):
        inst_mask = cv2.resize(inst_mask, (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)
    pcd = read_v13_pcd(pcd_path)
    pts_lidar = np.stack([pcd["x"], pcd["y"], pcd["z"]], axis=-1).astype(np.float64)
    pts_lbl = pcd["point_label"].astype(np.int64)
    pts_cam_all, u_all, v_all, valid_z = project_points_to_image(pts_lidar, ds.T_l2c, ds.K)
    u_int = np.round(u_all).astype(np.int32)
    v_int = np.round(v_all).astype(np.int32)
    in_fov = valid_z & (u_int >= 0) & (u_int < ds.W) & (v_int >= 0) & (v_int < ds.H)
    mask_at_pt = np.zeros(len(pts_cam_all), dtype=np.int32)
    mask_at_pt[in_fov] = inst_mask[v_int[in_fov], u_int[in_fov]]
    sel = in_fov & (mask_at_pt == (oid + 1)) & (pts_cam_all[:, 2] > 0.25)
    return pts_cam_all[sel], pts_lbl[sel], inst_mask


def stratified_sample_synth(pts_vis: np.ndarray, pts_cls: np.ndarray, keep_all: bool, max_total: int = 650) -> Tuple[np.ndarray, np.ndarray]:
    if keep_all or len(pts_cls) <= max_total:
        return pts_vis, pts_cls
    idx_red = np.nonzero(pts_cls == 0)[0]
    idx_bg = np.nonzero(pts_cls == -1)[0]
    idx_fg = np.nonzero(pts_cls == 1)[0]

    # Preserve all red protruding-bag points (cap only if unexpectedly huge)
    if len(idx_red) > 300:
        idx_red = idx_red[np.linspace(0, len(idx_red) - 1, 300, dtype=np.int64)]
    max_bg = min(len(idx_bg), 100)
    if max_bg > 0:
        idx_bg = idx_bg[np.linspace(0, len(idx_bg) - 1, max_bg, dtype=np.int64)]
    rem = max(0, max_total - len(idx_red) - len(idx_bg))
    if len(idx_fg) > rem and rem > 0:
        idx_fg = idx_fg[np.linspace(0, len(idx_fg) - 1, rem, dtype=np.int64)]
    elif rem == 0:
        idx_fg = idx_fg[:0]

    chosen = np.concatenate([idx_fg, idx_red, idx_bg])
    return pts_vis[chosen], pts_cls[chosen]


def export_synth_cases(ds: BaleFrameDataset, model: torch.nn.Module, device: torch.device) -> List[Dict]:
    targets = ["protruding_bag", "torn_flat", "tilted", "sparse_occluded"]
    chosen: Dict[str, Dict] = {}

    for f_idx in range(len(ds)):
        item = ds[f_idx]
        raw_b = collate_frame_batch([item])
        if raw_b.get("empty", False):
            continue
        batch = move_batch_to_device(raw_b, device)
        preds = model(batch)
        n_m1 = preds["n_cam"].cpu().numpy()
        z_m1 = preds["z_c"].cpu().numpy()
        pc_m1 = preds["p_c"].cpu().numpy()
        vp_m1 = torch.sigmoid(preds["valid_logit"]).cpu().numpy()

        for b_idx, inst in enumerate(item["instances"]):
            c = inst["condition"]
            if c not in targets:
                continue
            pts = inst["raw_pts_cam"].astype(np.float64)
            rc = inst["r_c"].astype(np.float64)
            n_r3, z_r3, pc_r3, _ = ransac_3d_plane(pts, rc, seed=42 + f_idx * 20 + b_idx)

            n_gt = inst["n_cam_gt"].astype(np.float64)
            z_gt = float(inst["z_c_gt"])
            pc_gt = inst["pc_cam_gt"].astype(np.float64)

            ang_m1 = float(np.degrees(np.arccos(np.clip(np.dot(n_m1[b_idx], n_gt), -1.0, 1.0))))
            ang_r3 = float(np.degrees(np.arccos(np.clip(np.dot(n_r3, n_gt), -1.0, 1.0))))
            dz_m1 = abs(float(z_m1[b_idx]) - z_gt) * 1000.0
            dz_r3 = abs(float(z_r3) - z_gt) * 1000.0

            score = -1.0
            if c == "protruding_bag" and ang_r3 > 8.0 and ang_m1 < 3.5:
                score = ang_r3 - ang_m1 + dz_r3 * 0.05
            elif c == "sparse_occluded" and len(pts) < 80 and ang_r3 > 20.0 and ang_m1 < 8.0:
                score = ang_r3 - ang_m1
            elif c == "torn_flat" and ang_m1 < 3.0 and dz_m1 < 8.0:
                score = 10.0 - ang_m1
            elif c == "tilted" and ang_m1 < 4.5 and abs(float(n_gt[0])) > 0.20:
                score = abs(float(n_gt[0])) * 20.0 - ang_m1

            if score > 0 and (c not in chosen or score > chosen[c]["score"]):
                chosen[c] = {
                    "score": score,
                    "stem": item["stem"],
                    "inst": inst,
                    "n_m1": n_m1[b_idx].astype(np.float64),
                    "z_m1": float(z_m1[b_idx]),
                    "pc_m1": pc_m1[b_idx].astype(np.float64),
                    "vp_m1": float(vp_m1[b_idx]),
                    "n_r3": n_r3,
                    "z_r3": float(z_r3),
                    "pc_r3": pc_r3,
                    "ang_m1": ang_m1,
                    "ang_r3": ang_r3,
                    "dz_m1": dz_m1,
                    "dz_r3": dz_r3,
                }

    assert len(chosen) == 4, f"Missing synthetic conditions: {set(targets) - set(chosen.keys())}"

    meta_cn = {
        "protruding_bag": {
            "id": "protruding_bag",
            "pill": "难题 1：塑料袋前凸鼓包",
            "title": "场景一：包装袋向前鼓包翘起（测试集真实样本）",
            "guide": "请看红色三角代表的鼓包塑料袋（向前凸出约 10 cm）。传统方法误把鼓包当成包面，红色拟合面整体被往前拉、斜了；新模型 M1（深蓝色面）直接贴紧后方的绿色标准棉包主体。",
            "rec_view": "top",
            "rec_view_label": "推荐点「俯视断面」查看鼓包距离差",
        },
        "torn_flat": {
            "id": "torn_flat",
            "pill": "难题 2：袋子破口但贴平",
            "title": "场景二：包装袋撕裂发黑但表面贴平（测试集真实样本）",
            "guide": "照片里棉包表面有明显破口，但雷达点云其实很平整。新模型 M1 综合了 3D 点云与图像上下文，没有被图像上的假破口误导，角度与深度都紧贴绿色标准面。",
            "rec_view": "iso",
            "rec_view_label": "推荐用「斜侧 3D 视角」对比平面贴合度",
        },
        "tilted": {
            "id": "tilted",
            "pill": "难题 3：棉包整体真实摆歪",
            "title": "场景三：棉包堆垛时整体明显摆歪（测试集真实样本）",
            "guide": "这是一块本身就歪斜摆放的棉包（不是包装袋鼓包）。点击「俯视断面」可见整排蓝色点都是斜的，新模型 M1 正确跟着整包倾斜，没有强行掰成竖直。",
            "rec_view": "top",
            "rec_view_label": "推荐点「俯视断面」查看整包倾斜角度",
        },
        "sparse_occluded": {
            "id": "sparse_occluded",
            "pill": "难题 4：雷达只扫到一条横线",
            "title": "场景四：近距盲区或遮挡，只扫到窄条扫描线（测试集真实样本）",
            "guide": "点击「侧视断面」一眼看穿痛点：激光只剩一条窄横线（上下没高度分布），传统 RANSAC-3D 的红色平面上下俯仰彻底翻车；新模型 M1 借助相机画面稳稳守住竖直姿态。",
            "rec_view": "side",
            "rec_view_label": "推荐点「侧视断面」查看 RANSAC 仰翻对比",
        },
    }

    cases: List[Dict] = []
    for cond in targets:
        rec = chosen[cond]
        inst = rec["inst"]
        stem = rec["stem"]
        oid = int(inst["obj_id"])
        R_fr = inst["R_frustum"].astype(np.float64)
        pc_origin = inst["pc_cam_gt"].astype(np.float64)

        pts_cam, pts_cls, inst_mask = extract_full_mask_pcd(ds, stem, oid)
        assert len(pts_cam) > 0, f"Empty mask pcd for {stem} #{oid}"
        pts_vis_all = cam_pts_to_vis(pts_cam, pc_origin, R_fr)
        # Filter extreme outliers only for plane span, keep all classes in sampling
        fg_mask_all = (pts_cls == 1) & (np.abs(pts_vis_all[:, 2]) < 0.8)
        half_w, half_h = compute_plane_span(pts_vis_all, fg_mask_all)

        pts_vis, pts_cls_s = stratified_sample_synth(
            pts_vis_all, pts_cls, keep_all=(cond == "sparse_occluded"), max_total=650
        )

        img_bgr = cv2.imread(os.path.join(ds.data_dir, "images", f"{stem}.png"), cv2.IMREAD_COLOR)
        rgb_b64 = encode_rgb_crop(img_bgr, inst_mask, oid, inst["anchor_2d"], (ds.W, ds.H), target_width=400, pad_ds=28)

        planes = {
            "gt": make_plane_record(inst["pc_cam_gt"], inst["n_cam_gt"], pc_origin, R_fr, half_w, half_h),
            "r3": make_plane_record(rec["pc_r3"], rec["n_r3"], pc_origin, R_fr, half_w, half_h),
            "m1": make_plane_record(rec["pc_m1"], rec["n_m1"], pc_origin, R_fr, half_w, half_h),
        }

        points_list = [
            [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4), int(lbl)]
            for p, lbl in zip(pts_vis, pts_cls_s)
        ]

        info = meta_cn[cond]
        cases.append({
            "id": info["id"],
            "is_real": False,
            "pill": info["pill"],
            "title": info["title"],
            "sample_tag": f"测试集 {stem} · 棉包 #{oid}",
            "guide": info["guide"],
            "rec_view": info["rec_view"],
            "rec_view_label": info["rec_view_label"],
            "rgb_crop_b64": rgb_b64,
            "point_counts": {
                "raw_total": int(len(pts_cam)),
                "shown_total": int(len(points_list)),
                "body": int(np.sum(pts_cls_s == 1)),
                "protruding": int(np.sum(pts_cls_s == 0)),
                "bg_near": int(np.sum(pts_cls_s == -1)),
                "far_outliers_total": 0,
                "far_max_z_m": None,
            },
            "metrics": {
                "gt_z_m": round(float(inst["z_c_gt"]), 3),
                "r3_z_m": round(rec["z_r3"], 3),
                "m1_z_m": round(rec["z_m1"], 3),
                "r3_ang_deg": round(rec["ang_r3"], 2),
                "m1_ang_deg": round(rec["ang_m1"], 2),
                "r3_dz_mm": round(rec["dz_r3"], 1),
                "m1_dz_mm": round(rec["dz_m1"], 1),
                "m1_valid_prob": round(rec["vp_m1"], 3),
            },
            "planes": planes,
            "points": points_list,
        })
    return cases


def compute_res_stats(pts_cam: np.ndarray, pc_cam: np.ndarray, n_cam: np.ndarray) -> Tuple[float, float]:
    res = np.abs((pts_cam - pc_cam[None, :]) @ n_cam)
    return float(np.median(res) * 1000.0), float(np.mean(res < 0.05))


def build_real_case_record(
    ds_real: BaleFrameDataset,
    stem: str,
    oid: int,
    item: Dict,
    inst: Dict,
    n_m1: np.ndarray,
    z_m1: float,
    pc_m1: np.ndarray,
    vp_m1: float,
    n_r3: np.ndarray,
    z_r3: float,
    pc_r3: np.ndarray,
    case_meta: Dict,
) -> Dict:
    R_fr = inst["R_frustum"].astype(np.float64)
    pc_origin = pc_m1.astype(np.float64)

    pts_cam, _, inst_mask = extract_full_mask_pcd(ds_real, stem, oid)
    assert len(pts_cam) > 0, f"Empty real pcd for {stem} #{oid}"

    pts_vis_all = cam_pts_to_vis(pts_cam, pc_origin, R_fr)
    res_m1 = np.abs((pts_cam - pc_m1[None, :]) @ n_m1)
    med_m1_mm, in5_m1 = compute_res_stats(pts_cam, pc_m1, n_m1)
    med_r3_mm, in5_r3 = compute_res_stats(pts_cam, pc_r3, n_r3)
    ang_diff = float(np.degrees(np.arccos(np.clip(np.dot(n_m1, n_r3), -1.0, 1.0))))

    z_vis = pts_vis_all[:, 2]
    near_mask = z_vis >= -0.85
    far_mask = z_vis < -0.85

    cls_all = np.full((len(pts_cam),), -1, dtype=np.int64)
    cls_all[near_mask & (res_m1 < 0.05)] = 1
    cls_all[near_mask & (res_m1 >= 0.05)] = -1
    cls_all[far_mask] = -2

    # Compute plane size from near-plane points
    half_w, half_h = compute_plane_span(pts_vis_all, cls_all == 1)

    # Sample near points (<= 550)
    idx_fg = np.nonzero(cls_all == 1)[0]
    idx_bg = np.nonzero(cls_all == -1)[0]
    max_bg = min(len(idx_bg), 150)
    if max_bg > 0:
        idx_bg = idx_bg[np.linspace(0, len(idx_bg) - 1, max_bg, dtype=np.int64)]
    rem_fg = max(0, 550 - len(idx_bg))
    if len(idx_fg) > rem_fg and rem_fg > 0:
        idx_fg = idx_fg[np.linspace(0, len(idx_fg) - 1, rem_fg, dtype=np.int64)]
    near_chosen = np.concatenate([idx_fg, idx_bg])
    pts_near_vis = pts_vis_all[near_chosen]
    cls_near = cls_all[near_chosen]

    # Compress extreme background pass-through points into Z_vis in [-0.95, -0.72]
    n_far = int(np.sum(far_mask))
    far_max_z_m: Optional[float] = None
    if n_far > 0:
        far_z_cam = pts_cam[far_mask, 2]
        far_max_z_m = float(np.max(far_z_cam))
        idx_far = np.nonzero(far_mask)[0]
        if len(idx_far) > 80:
            idx_far = idx_far[np.linspace(0, len(idx_far) - 1, 80, dtype=np.int64)]
        pts_far_vis = pts_vis_all[idx_far].copy()
        fz = pts_cam[idx_far, 2]
        fmin, fmax = float(np.min(fz)), float(np.max(fz))
        t_norm = (fz - fmin) / max(1e-6, fmax - fmin)
        pts_far_vis[:, 2] = -0.72 - 0.23 * t_norm
        cls_far = np.full((len(pts_far_vis),), -2, dtype=np.int64)
        pts_out = np.vstack([pts_near_vis, pts_far_vis])
        cls_out = np.concatenate([cls_near, cls_far])
    else:
        pts_out = pts_near_vis
        cls_out = cls_near

    img_bgr = cv2.imread(os.path.join(ds_real.data_dir, "images", f"{stem}{ds_real.img_ext}"), cv2.IMREAD_COLOR)
    rgb_b64 = encode_rgb_crop(img_bgr, inst_mask, oid, inst["anchor_2d"], (ds_real.W, ds_real.H), target_width=420, pad_ds=28)

    planes = {
        "r3": make_plane_record(pc_r3, n_r3, pc_origin, R_fr, half_w, half_h),
        "m1": make_plane_record(pc_m1, n_m1, pc_origin, R_fr, half_w, half_h),
    }

    points_list = [
        [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4), int(lbl)]
        for p, lbl in zip(pts_out, cls_out)
    ]

    return {
        "id": case_meta["id"],
        "is_real": True,
        "pill": case_meta["pill"],
        "title": case_meta["title"],
        "sample_tag": f"实车录像 {stem} · 棉包 #{oid}（无人工真值）",
        "guide": case_meta["guide"],
        "rec_view": case_meta["rec_view"],
        "rec_view_label": case_meta["rec_view_label"],
        "rgb_crop_b64": rgb_b64,
        "point_counts": {
            "raw_total": int(len(pts_cam)),
            "shown_total": int(len(points_list)),
            "body": int(np.sum(cls_out == 1)),
            "protruding": 0,
            "bg_near": int(np.sum(cls_out == -1)),
            "far_outliers_shown": int(np.sum(cls_out == -2)),
            "far_outliers_total": n_far,
            "far_max_z_m": round(far_max_z_m, 2) if far_max_z_m is not None else None,
        },
        "metrics": {
            "r3_z_m": round(float(z_r3), 3),
            "m1_z_m": round(float(z_m1), 3),
            "m1_vs_r3_ang_deg": round(ang_diff, 2),
            "m1_med_res_mm": round(med_m1_mm, 1),
            "r3_med_res_mm": round(med_r3_mm, 1),
            "m1_in5_pct": round(in5_m1 * 100.0, 1),
            "r3_in5_pct": round(in5_r3 * 100.0, 1),
            "m1_valid_prob": round(float(vp_m1), 3),
        },
        "planes": planes,
        "points": points_list,
    }


def export_real_cases(ds_real: BaleFrameDataset, model: torch.nn.Module, device: torch.device) -> List[Dict]:
    # 1) Case 5: frame_000001 obj 4 (19.1m background pass-through outliers)
    idx_001 = ds_real.stems.index("frame_000001")
    item_001 = ds_real[idx_001]
    raw_b1 = collate_frame_batch([item_001])
    preds_1 = model(move_batch_to_device(raw_b1, device))
    b_target = None
    for b_idx, inst in enumerate(item_001["instances"]):
        if int(inst["obj_id"]) == 4:
            b_target = b_idx
            break
    assert b_target is not None, "frame_000001 obj_id=4 not found"
    inst_1 = item_001["instances"][b_target]
    n_m1_1 = preds_1["n_cam"][b_target].cpu().numpy().astype(np.float64)
    z_m1_1 = float(preds_1["z_c"][b_target].cpu().item())
    pc_m1_1 = preds_1["p_c"][b_target].cpu().numpy().astype(np.float64)
    vp_m1_1 = float(torch.sigmoid(preds_1["valid_logit"][b_target]).cpu().item())
    n_r3_1, z_r3_1, pc_r3_1, _ = ransac_3d_plane(
        inst_1["raw_pts_cam"].astype(np.float64), inst_1["r_c"].astype(np.float64), seed=100 + idx_001 * 20 + b_target
    )

    real_leak = build_real_case_record(
        ds_real, "frame_000001", 4, item_001, inst_1,
        n_m1_1, z_m1_1, pc_m1_1, vp_m1_1, n_r3_1, z_r3_1, pc_r3_1,
        case_meta={
            "id": "real_leak",
            "pill": "实车真数据：含 19m 穿点杂点",
            "title": "实车抓包片段：背景穿点漏入掩码 (frame_000001 · 棉包 #4)",
            "guide": "这是一例真实叉车测试画面：由于掩码边上漏进远处墙壁激光穿点（最远达 19 m，图中深灰色点已压缩距离便于同框查看），传统方法和新模型 M1 都必须锁死在前方 ~4.91 m 的棉包表面，不能被后墙拉走。",
            "rec_view": "top",
            "rec_view_label": "推荐点「俯视断面」查看远近点分布",
        },
    )

    # 2) Case 6: frame_000039 preferred, fallback across first 60 frames
    search_indices = []
    if "frame_000039" in ds_real.stems:
        search_indices.append(ds_real.stems.index("frame_000039"))
    for i in range(min(60, len(ds_real))):
        if i not in search_indices:
            search_indices.append(i)

    best_norm_args = None
    best_score = -1e9
    chosen_from_39 = False

    for f_idx in search_indices:
        stem = ds_real.stems[f_idx]
        item = ds_real[f_idx]
        if len(item["instances"]) == 0:
            continue
        raw_b = collate_frame_batch([item])
        preds = model(move_batch_to_device(raw_b, device))
        msk_path = os.path.join(ds_real.data_dir, "masks", f"{stem}_inst.png")
        inst_mask = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
        if (inst_mask.shape[1], inst_mask.shape[0]) != (ds_real.W, ds_real.H):
            inst_mask = cv2.resize(inst_mask, (ds_real.W, ds_real.H), interpolation=cv2.INTER_NEAREST)

        for b_idx, inst in enumerate(item["instances"]):
            oid = int(inst["obj_id"])
            pts = inst["raw_pts_cam"].astype(np.float64)
            if len(pts) < 200:
                continue
            rc = inst["r_c"].astype(np.float64)
            n_m1 = preds["n_cam"][b_idx].cpu().numpy().astype(np.float64)
            z_m1 = float(preds["z_c"][b_idx].cpu().item())
            pc_m1 = preds["p_c"][b_idx].cpu().numpy().astype(np.float64)
            vp_m1 = float(torch.sigmoid(preds["valid_logit"][b_idx]).cpu().item())
            n_r3, z_r3, pc_r3, _ = ransac_3d_plane(pts, rc, seed=100 + f_idx * 20 + b_idx)

            res_r3 = np.abs((pts - pc_r3[None, :]) @ n_r3)
            r3_in3 = float(np.mean(res_r3 < 0.03))
            ang_diff = float(np.degrees(np.arccos(np.clip(np.dot(n_m1, n_r3), -1.0, 1.0))))
            ys, xs = np.nonzero(inst_mask == (oid + 1))
            if len(xs) == 0:
                continue
            non_edge = (xs.min() > 40) and (xs.max() < ds_real.W - 40) and (ys.min() > 20) and (ys.max() < ds_real.H - 20)
            fg_pts = int(np.sum(np.abs(pts[:, 2] - z_m1) < 0.85))
            if fg_pts >= 200 and r3_in3 >= 0.85 and ang_diff < 8.0 and non_edge:
                center_dist = abs(float(inst["anchor_2d"][0]) - ds_real.W * 0.5)
                sc = r3_in3 * 100.0 - ang_diff * 4.0 - center_dist * 0.02
                if sc > best_score:
                    best_score = sc
                    best_norm_args = (stem, oid, item, inst, n_m1, z_m1, pc_m1, vp_m1, n_r3, z_r3, pc_r3)
                    chosen_from_39 = (stem == "frame_000039")
        if chosen_from_39 and best_norm_args is not None:
            break

    assert best_norm_args is not None, "No clean non-edge real instance matched criteria in first 60 frames"
    stem, oid, item, inst, n_m1, z_m1, pc_m1, vp_m1, n_r3, z_r3, pc_r3 = best_norm_args
    real_normal = build_real_case_record(
        ds_real, stem, oid, item, inst,
        n_m1, z_m1, pc_m1, vp_m1, n_r3, z_r3, pc_r3,
        case_meta={
            "id": "real_normal",
            "pill": f"实车真数据：常规棉包 ({stem})",
            "title": f"实车常规抓包帧：零样本直接贴合真雷达点 ({stem} · 棉包 #{oid})",
            "guide": "这是实车仓库里的一块正常棉包（模型从未见过任何实车图片直接零样本跑出结果）。旋转视角可以看到，深蓝色 M1 平面与红色 RANSAC 参考面几乎重合贴紧在实车棉包前表面上。",
            "rec_view": "iso",
            "rec_view_label": "推荐用「斜侧 3D 视角」观察真实点云贴合度",
        },
    )
    return [real_leak, real_normal]


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(ROOT, "checkpoints/M1_best.pt"), map_location=device, weights_only=False)
    model = build_model("M1", pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds_synth = BaleFrameDataset(os.path.join(ROOT, "data/bale_v13_synth"), split="test", augment=False)
    ds_real = BaleFrameDataset(REAL_EPISODE_DIR, augment=False)

    synth_cases = export_synth_cases(ds_synth, model, device)
    real_cases = export_real_cases(ds_real, model, device)
    all_cases = synth_cases + real_cases

    out_path = os.path.join(ROOT, "results/vis_3d_cases.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": all_cases}, f, ensure_ascii=False, indent=2)

    print(f"Exported {len(all_cases)} 3D cases -> {out_path} ({os.path.getsize(out_path) // 1024} KB)")
    for c in all_cases:
        print(f"  - {c['id']}: {c['sample_tag']}, pts={c['point_counts']}, metrics={c['metrics']}")


if __name__ == "__main__":
    main()
