"""Unified v1.3 Cotton-Bale Frame/Instance Dataset for both synthetic and real episodes."""

import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.geometry import (
    compute_edt_anchor,
    frustum_rotation_from_ray,
    normal_orient_toward_cam,
    pinhole_ray,
    project_points_to_image,
    read_v13_pcd,
    transform_plane,
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class BaleFrameDataset(Dataset):
    """Loads v1.3 frames (RGB + inst_mask + PCD + labels/prelabels) and extracts per-instance inputs.

    Works seamlessly on both `data/bale_v13_synth` and real delivery episodes such as
    `clamp_agv_old_01_20261122_172448_003` (automatically resizing 1920x1080 -> 640x360 and scaling K).
    """

    def __init__(
        self,
        data_dir: str,
        stems: Optional[List[str]] = None,
        split: Optional[str] = None,
        target_wh: Tuple[int, int] = (640, 360),
        num_pts: int = 256,
        roi_size: int = 128,
        augment: bool = False,
        seed: int = 42,
    ):
        self.data_dir = os.path.expanduser(data_dir)
        self.W, self.H = target_wh
        self.num_pts = num_pts
        self.roi_size = roi_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        with open(os.path.join(self.data_dir, "calib/camera_lidar_calib.json")) as f:
            calib = json.load(f)
        self.orig_w = int(calib["camera"]["width"])
        self.orig_h = int(calib["camera"]["height"])
        K_orig = np.array(calib["camera"]["cam_K"], dtype=np.float64)
        self.K = K_orig.copy()
        self.K[0, :] *= float(self.W) / float(self.orig_w)
        self.K[1, :] *= float(self.H) / float(self.orig_h)
        self.T_l2c = np.array(calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)
        self.T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)

        self.label_dir = (
            "labels" if os.path.isdir(os.path.join(self.data_dir, "labels")) else "prelabels"
        )
        if stems is not None:
            self.stems = list(stems)
        elif split is not None and os.path.isfile(os.path.join(self.data_dir, "splits.json")):
            with open(os.path.join(self.data_dir, "splits.json")) as f:
                self.stems = list(json.load(f)[split])
        else:
            files = sorted(os.listdir(os.path.join(self.data_dir, self.label_dir)))
            self.stems = [os.path.splitext(fn)[0] for fn in files if fn.endswith(".json")]

        # Pre-check image extension
        img_files = os.listdir(os.path.join(self.data_dir, "images"))
        self.img_ext = os.path.splitext(img_files[0])[1] if img_files else ".png"

    def __len__(self) -> int:
        return len(self.stems)

    def _prepare_image_tensor(self, img_bgr: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        if (img_bgr.shape[1], img_bgr.shape[0]) != (self.W, self.H):
            img_bgr = cv2.resize(img_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.augment:
            alpha = float(self.rng.uniform(0.85, 1.15))
            beta = float(self.rng.uniform(-0.06, 0.06))
            img_rgb = np.clip(img_rgb * alpha + beta, 0.0, 1.0)
        img_norm = (img_rgb - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1)).contiguous()  # (3, H, W)
        return img_t, img_rgb

    def __getitem__(self, idx: int) -> Dict:
        stem = self.stems[idx]
        img_path = os.path.join(self.data_dir, "images", f"{stem}{self.img_ext}")
        msk_path = os.path.join(self.data_dir, "masks", f"{stem}_inst.png")
        pcd_path = os.path.join(self.data_dir, "pcd", f"{stem}.pcd")
        lbl_path = os.path.join(self.data_dir, self.label_dir, f"{stem}.json")

        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        inst_mask = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
        if (inst_mask.shape[1], inst_mask.shape[0]) != (self.W, self.H):
            inst_mask = cv2.resize(inst_mask, (self.W, self.H), interpolation=cv2.INTER_NEAREST)

        img_t, img_rgb = self._prepare_image_tensor(img_bgr)
        pcd = read_v13_pcd(pcd_path)
        with open(lbl_path) as f:
            lbl = json.load(f)

        pts_lidar = np.stack([pcd["x"], pcd["y"], pcd["z"]], axis=-1).astype(np.float64)
        pts_inten = pcd["intensity"].astype(np.float32)
        pts_lbl_raw = pcd["point_label"].astype(np.int64)
        pts_cam_all, u_all, v_all, valid_z = project_points_to_image(pts_lidar, self.T_l2c, self.K)

        u_int = np.round(u_all).astype(np.int32)
        v_int = np.round(v_all).astype(np.int32)
        in_fov = valid_z & (u_int >= 0) & (u_int < self.W) & (v_int >= 0) & (v_int < self.H)
        mask_at_pt = np.zeros(len(pts_cam_all), dtype=np.int32)
        mask_at_pt[in_fov] = inst_mask[v_int[in_fov], u_int[in_fov]]

        instances = []
        for obj in lbl["pcd"]["objs"]:
            oid = int(obj["id"])
            inst_bool = inst_mask == (oid + 1)
            if not np.any(inst_bool):
                continue

            u_c, v_c, edt_map = compute_edt_anchor(inst_bool)
            r_c = pinhole_ray(u_c, v_c, self.K)
            R_fr = frustum_rotation_from_ray(r_c)

            # Points projecting into un-eroded instance mask
            sel = in_fov & (mask_at_pt == (oid + 1)) & (pts_cam_all[:, 2] > 0.25)
            sel_idx = np.nonzero(sel)[0]
            n_raw = len(sel_idx)

            # Robust foreground depth anchor (immune to far back-wall pass-through outliers)
            if n_raw > 0:
                z_vals = pts_cam_all[sel_idx, 2]
                z_p15 = float(np.percentile(z_vals, 15))
                fg_mask = z_vals <= (z_p15 + 0.80)
                z_init = float(np.median(z_vals[fg_mask])) if np.any(fg_mask) else float(np.median(z_vals))
            else:
                z_init = 3.5

            if self.augment and n_raw > 12 and self.rng.random() < 0.25:
                keep_ratio = float(self.rng.uniform(0.4, 0.9))
                n_keep = max(8, int(n_raw * keep_ratio))
                sel_idx = self.rng.choice(sel_idx, size=n_keep, replace=False)
                n_raw = len(sel_idx)

            pt_feat = np.zeros((self.num_pts, 12), dtype=np.float32)
            pt_uv_grid = np.zeros((self.num_pts, 1, 2), dtype=np.float32)
            pt_valid = np.zeros((self.num_pts,), dtype=np.float32)
            pt_cam_sample = np.zeros((self.num_pts, 3), dtype=np.float32)
            aux_lbl = np.full((self.num_pts,), -100, dtype=np.int64)

            pc_init = z_init * r_c
            if n_raw > 0:
                if n_raw > self.num_pts:
                    z_vals_cur = pts_cam_all[sel_idx, 2]
                    z_p15_cur = float(np.percentile(z_vals_cur, 15))
                    fg_sel = sel_idx[z_vals_cur <= (z_p15_cur + 0.80)]
                    bg_sel = sel_idx[z_vals_cur > (z_p15_cur + 0.80)]
                    max_fg = min(len(fg_sel), int(0.90 * self.num_pts)) if len(bg_sel) > 0 else self.num_pts
                    if max_fg < len(fg_sel):
                        fg_chosen = (
                            self.rng.choice(fg_sel, size=max_fg, replace=False)
                            if self.augment
                            else fg_sel[np.linspace(0, len(fg_sel) - 1, max_fg, dtype=np.int64)]
                        )
                    else:
                        fg_chosen = fg_sel
                    rem = self.num_pts - len(fg_chosen)
                    if rem > 0 and len(bg_sel) > 0:
                        n_bg = min(rem, len(bg_sel))
                        bg_chosen = (
                            self.rng.choice(bg_sel, size=n_bg, replace=False)
                            if self.augment
                            else bg_sel[np.linspace(0, len(bg_sel) - 1, n_bg, dtype=np.int64)]
                        )
                        chosen = np.concatenate([fg_chosen, bg_chosen])
                    else:
                        chosen = fg_chosen
                    n_use = len(chosen)
                else:
                    chosen = sel_idx
                    n_use = n_raw

                p_c_pts = pts_cam_all[chosen].copy()
                if self.augment:
                    p_c_pts += self.rng.normal(0.0, 0.003, size=p_c_pts.shape)

                p_loc = (p_c_pts - pc_init[None, :]) @ R_fr.T
                p_loc_clip = np.clip(p_loc, -2.5, 2.5)
                xl, yl, zl = p_loc_clip[:, 0], p_loc_clip[:, 1], p_loc_clip[:, 2]
                u_sel = u_all[chosen]
                v_sel = v_all[chosen]
                ui = np.clip(np.round(u_sel).astype(np.int32), 0, self.W - 1)
                vi = np.clip(np.round(v_sel).astype(np.int32), 0, self.H - 1)
                edt_vals = edt_map[vi, ui]

                pt_feat[:n_use, 0:3] = p_loc_clip.astype(np.float32)
                pt_feat[:n_use, 3] = (xl * zl).astype(np.float32)
                pt_feat[:n_use, 4] = (yl * zl).astype(np.float32)
                pt_feat[:n_use, 5] = (xl * xl).astype(np.float32)
                pt_feat[:n_use, 6] = (yl * yl).astype(np.float32)
                pt_feat[:n_use, 7] = (xl * yl).astype(np.float32)
                pt_feat[:n_use, 8] = (p_c_pts[:, 2] / 5.0).astype(np.float32)
                pt_feat[:n_use, 9] = (pts_inten[chosen] / 100.0).astype(np.float32)
                pt_feat[:n_use, 10] = (edt_vals / 50.0).astype(np.float32)
                pt_feat[:n_use, 11] = 1.0

                pt_uv_grid[:n_use, 0, 0] = (2.0 * (u_sel + 0.5) / self.W - 1.0).astype(np.float32)
                pt_uv_grid[:n_use, 0, 1] = (2.0 * (v_sel + 0.5) / self.H - 1.0).astype(np.float32)
                pt_valid[:n_use] = 1.0
                pt_cam_sample[:n_use] = p_c_pts.astype(np.float32)

                # Map v1.3 point_label {-1, 0, 1} -> {0, 1, 2}
                lbl_map = {-1: 0, 0: 1, 1: 2}
                raw_l = pts_lbl_raw[chosen]
                aux_lbl[:n_use] = np.array([lbl_map.get(int(v), -100) for v in raw_l], dtype=np.int64)

            # Instance RoI 8x8 sampling grid & mask for M1 global visual context (ONNX-native!)
            ys, xs = np.nonzero(inst_bool)
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            bw, bh = max(2.0, x1 - x0 + 1.0), max(2.0, y1 - y0 + 1.0)
            px0 = max(0.0, x0 - 0.12 * bw)
            px1 = min(self.W - 1.0, x1 + 0.12 * bw)
            py0 = max(0.0, y0 - 0.12 * bh)
            py1 = min(self.H - 1.0, y1 + 0.12 * bh)

            gx = np.linspace(px0, px1, 8, dtype=np.float32)
            gy = np.linspace(py0, py1, 8, dtype=np.float32)
            gxx, gyy = np.meshgrid(gx, gy)
            roi_grid = np.stack(
                [2.0 * (gxx + 0.5) / self.W - 1.0, 2.0 * (gyy + 0.5) / self.H - 1.0], axis=-1
            ).astype(np.float32)  # (8, 8, 2)
            roi_mask = inst_bool[np.round(gyy).astype(np.int32), np.round(gxx).astype(np.int32)].astype(np.float32)[None, :, :]

            # 7-channel 128x128 ROI crop for RGB-XYZD-RoI (M2) baseline
            ix0, iy0, ix1, iy1 = int(px0), int(py0), int(np.ceil(px1)) + 1, int(np.ceil(py1)) + 1
            crop_rgb = cv2.resize(img_rgb[iy0:iy1, ix0:ix1], (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)
            crop_rgb = (crop_rgb - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
            xyzd = np.zeros((self.roi_size, self.roi_size, 4), dtype=np.float32)
            if n_raw > 0:
                u_crop = ((u_all[sel_idx] - ix0) / max(1.0, float(ix1 - ix0)) * self.roi_size).astype(np.int32)
                v_crop = ((v_all[sel_idx] - iy0) / max(1.0, float(iy1 - iy0)) * self.roi_size).astype(np.int32)
                ok_c = (u_crop >= 0) & (u_crop < self.roi_size) & (v_crop >= 0) & (v_crop < self.roi_size)
                pts_c_sel = pts_cam_all[sel_idx][ok_c]
                p_loc_sel = np.clip((pts_c_sel - pc_init[None, :]) @ R_fr.T, -2.5, 2.5)
                xyzd[v_crop[ok_c], u_crop[ok_c], 0:3] = p_loc_sel.astype(np.float32)
                xyzd[v_crop[ok_c], u_crop[ok_c], 3] = 1.0
            roi_7ch = np.concatenate([crop_rgb, xyzd], axis=-1).transpose(2, 0, 1).astype(np.float32)

            # Ground truth (None on unannotated real prelabel frames)
            has_gt = obj.get("plane_normal") is not None and obj.get("depth_point") is not None
            if has_gt:
                n_l = np.array(obj["plane_normal"], dtype=np.float64)
                pc_l = np.array(obj["depth_point"], dtype=np.float64)
                n_cam_gt, pc_cam_gt = transform_plane(n_l, pc_l, self.T_l2c)
                n_cam_gt = normal_orient_toward_cam(n_cam_gt)
                z_c_gt = float(pc_cam_gt[2])
                valid_gt = float(obj["valid"]) if obj.get("valid") is not None else 1.0
            else:
                n_cam_gt = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                pc_cam_gt = np.array([0.0, 0.0, z_init], dtype=np.float64)
                z_c_gt = z_init
                valid_gt = 1.0

            instances.append({
                "stem": stem,
                "obj_id": oid,
                "condition": obj.get("condition", "real"),
                "anchor_2d": np.array([u_c, v_c], dtype=np.float32),
                "r_c": r_c.astype(np.float32),
                "R_frustum": R_fr.astype(np.float32),
                "z_init": np.float32(z_init),
                "pt_feat": pt_feat,
                "pt_uv_grid": pt_uv_grid,
                "pt_valid": pt_valid,
                "pt_cam_sample": pt_cam_sample,
                "aux_lbl": aux_lbl,
                "roi_grid": roi_grid,
                "roi_mask": roi_mask,
                "roi_7ch": roi_7ch,
                "raw_pts_cam": pts_cam_all[sel_idx].astype(np.float32) if n_raw > 0 else np.zeros((0, 3), dtype=np.float32),
                "n_cam_gt": n_cam_gt.astype(np.float32),
                "z_c_gt": np.float32(z_c_gt),
                "pc_cam_gt": pc_cam_gt.astype(np.float32),
                "valid_gt": np.float32(valid_gt),
                "has_gt": has_gt,
            })

        return {"stem": stem, "image": img_t, "instances": instances}


def collate_frame_batch(batch: List[Dict]) -> Dict:
    """Collate variable number of instances across B_img frames into flat instance tensors + img_idx."""
    images = torch.stack([b["image"] for b in batch], dim=0)
    flat_insts = []
    img_indices = []
    for f_idx, b in enumerate(batch):
        for inst in b["instances"]:
            flat_insts.append(inst)
            img_indices.append(f_idx)

    if len(flat_insts) == 0:
        return {"images": images, "empty": True}

    def stack_np(key: str, dtype=torch.float32) -> torch.Tensor:
        arr = np.stack([x[key] for x in flat_insts], axis=0)
        return torch.tensor(arr, dtype=dtype)

    return {
        "empty": False,
        "images": images,
        "img_idx": torch.tensor(img_indices, dtype=torch.long),
        "stems": [x["stem"] for x in flat_insts],
        "obj_ids": [x["obj_id"] for x in flat_insts],
        "conditions": [x["condition"] for x in flat_insts],
        "anchor_2d": stack_np("anchor_2d"),
        "r_c": stack_np("r_c"),
        "R_frustum": stack_np("R_frustum"),
        "z_init": stack_np("z_init"),
        "pt_feat": stack_np("pt_feat"),          # (B_inst, N, 7)
        "pt_uv_grid": stack_np("pt_uv_grid"),    # (B_inst, N, 1, 2)
        "pt_valid": stack_np("pt_valid"),        # (B_inst, N)
        "pt_cam_sample": stack_np("pt_cam_sample"),
        "aux_lbl": stack_np("aux_lbl", dtype=torch.long),
        "roi_grid": stack_np("roi_grid"),        # (B_inst, 8, 8, 2)
        "roi_mask": stack_np("roi_mask"),        # (B_inst, 1, 8, 8)
        "roi_7ch": stack_np("roi_7ch"),          # (B_inst, 7, 128, 128)
        "n_cam_gt": stack_np("n_cam_gt"),
        "z_c_gt": stack_np("z_c_gt"),
        "pc_cam_gt": stack_np("pc_cam_gt"),
        "valid_gt": stack_np("valid_gt"),
        "raw_pts_cam_list": [x["raw_pts_cam"] for x in flat_insts],
    }
