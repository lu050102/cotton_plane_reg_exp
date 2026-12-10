"""Curated real+synthetic cotton-bale dataset, domain augmentations, and masked multi-task loss."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.dataset import BaleFrameDataset, IMAGENET_MEAN, IMAGENET_STD
from src.geometry import (
    compute_edt_anchor,
    frustum_rotation_from_ray,
    normal_orient_toward_cam,
    pinhole_ray,
    project_points_to_image,
    read_v13_pcd,
    transform_plane,
)


class CuratedBaleDataset(BaleFrameDataset):
    """Dataset for curated real v1.3 cotton-bale labels and synthetic replay frames.

    Properly preserves confirmed `valid=0` (`invalid_confirmed`), masks out `uncertain_unlabeled`
    from both regression and valid-gate supervision, and supports dark-warehouse photometric
    simulation plus semi-synthetic geometric degradations on clean real instances.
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
        is_real: bool = True,
        enable_geo_aug: bool = False,
        dark_aug_prob: float = 0.35,
    ):
        super().__init__(
            data_dir=data_dir,
            stems=stems,
            split=split,
            target_wh=target_wh,
            num_pts=num_pts,
            roi_size=roi_size,
            augment=augment,
            seed=seed,
        )
        self.is_real = is_real
        self.enable_geo_aug = enable_geo_aug
        self.dark_aug_prob = dark_aug_prob

    def _prepare_image_tensor(self, img_bgr: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        if (img_bgr.shape[1], img_bgr.shape[0]) != (self.W, self.H):
            img_bgr = cv2.resize(img_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.augment:
            if float(self.rng.random()) < self.dark_aug_prob:
                alpha = float(self.rng.uniform(0.05, 0.35))
                gamma = float(self.rng.uniform(1.2, 2.4))
                noise_sigma = float(self.rng.uniform(0.003, 0.015))
                noise = self.rng.normal(0.0, noise_sigma, size=img_rgb.shape).astype(np.float32)
                img_rgb = np.power(np.clip(img_rgb, 0.0, 1.0), gamma) * alpha + noise
                img_rgb = np.clip(img_rgb, 0.0, 1.0)
            else:
                alpha = float(self.rng.uniform(0.70, 1.30))
                beta = float(self.rng.uniform(-0.08, 0.08))
                ch_scale = self.rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                img_rgb = np.clip(img_rgb * alpha * ch_scale + beta, 0.0, 1.0)
        img_norm = (img_rgb - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1)).contiguous()
        return img_t, img_rgb

    def _apply_semi_synth_degradation(
        self,
        pts_inst: np.ndarray,
        u_inst: np.ndarray,
        v_inst: np.ndarray,
        inten_inst: np.ndarray,
        lbl_inst: np.ndarray,
        edt_map: np.ndarray,
        n_cam_gt: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Apply scanline sparsity, front-bulge dome, and pass-through outlier augmentations."""
        did_scanline = False

        # 1. Horizontal scanline sparsity (p=0.20)
        if len(pts_inst) >= 60 and float(self.rng.random()) < 0.20:
            n_bands = 1 if float(self.rng.random()) < 0.5 else 2
            k_target = int(self.rng.integers(16, min(55, len(pts_inst)) + 1))
            v_lo = float(np.percentile(v_inst, 10))
            v_hi = float(np.percentile(v_inst, 90))
            if v_hi <= v_lo + 1.0:
                v_centers = [float(np.median(v_inst))]
            else:
                v_centers = [float(self.rng.uniform(v_lo, v_hi)) for _ in range(n_bands)]

            keep_set = set()
            per_band = max(8, k_target // len(v_centers))
            for vc in v_centers:
                order = np.argsort(np.abs(v_inst - vc))
                for idx in order[:per_band]:
                    keep_set.add(int(idx))
                    if len(keep_set) >= k_target:
                        break
                if len(keep_set) >= k_target:
                    break
            keep_idx = np.array(sorted(keep_set), dtype=np.int64)
            if len(keep_idx) >= 12:
                pts_inst = pts_inst[keep_idx]
                u_inst = u_inst[keep_idx]
                v_inst = v_inst[keep_idx]
                inten_inst = inten_inst[keep_idx]
                lbl_inst = lbl_inst[keep_idx]
                did_scanline = True

        # 2. Localized front-bulge dome along +n_cam_gt (p=0.25)
        body_indices = np.nonzero(lbl_inst == 1)[0]
        if len(body_indices) >= 12 and float(self.rng.random()) < 0.25:
            center_i = int(self.rng.choice(body_indices))
            p_center = pts_inst[center_i].copy()
            rad = float(self.rng.uniform(0.14, 0.26))
            amp = float(self.rng.uniform(0.06, 0.18))
            d2 = np.sum((pts_inst - p_center[None, :]) ** 2, axis=-1)
            dome_mask = (lbl_inst == 1) & (d2 < (rad ** 2))
            if np.any(dome_mask):
                delta = amp * (1.0 - d2[dome_mask] / (rad ** 2)) ** 2
                cand_pts = pts_inst[dome_mask] + delta[:, None] * n_cam_gt[None, :]
                ok_z = cand_pts[:, 2] > 0.25
                dome_idx = np.nonzero(dome_mask)[0][ok_z]
                delta_ok = delta[ok_z]
                cand_ok = cand_pts[ok_z]
                if len(dome_idx) > 0:
                    pts_inst[dome_idx] = cand_ok
                    u_new = self.K[0, 0] * (cand_ok[:, 0] / cand_ok[:, 2]) + self.K[0, 2]
                    v_new = self.K[1, 1] * (cand_ok[:, 1] / cand_ok[:, 2]) + self.K[1, 2]
                    u_inst[dome_idx] = np.clip(u_new, 0.0, self.W - 1.0)
                    v_inst[dome_idx] = np.clip(v_new, 0.0, self.H - 1.0)
                    bulge_relabel = delta_ok > 0.04
                    lbl_inst[dome_idx[bulge_relabel]] = 0  # maps to aux_lbl = 1

        # 3. Far pass-through outlier injection along ray (p=0.10)
        if len(pts_inst) >= 16 and float(self.rng.random()) < 0.10:
            ui = np.clip(np.round(u_inst).astype(np.int32), 0, self.W - 1)
            vi = np.clip(np.round(v_inst).astype(np.int32), 0, self.H - 1)
            edts = edt_map[vi, ui]
            low_thresh = float(np.percentile(edts, 35))
            edge_pool = np.nonzero(edts <= low_thresh)[0]
            if len(edge_pool) < 3:
                edge_pool = np.arange(len(pts_inst))
            max_out = min(10, max(3, len(pts_inst) // 4), len(edge_pool))
            if max_out >= 3:
                k_out = int(self.rng.integers(3, max_out + 1))
                out_idx = self.rng.choice(edge_pool, size=k_out, replace=False)
                d_push = self.rng.uniform(2.0, 10.0, size=k_out)
                scale = 1.0 + d_push / np.maximum(pts_inst[out_idx, 2], 0.5)
                pts_inst[out_idx] = pts_inst[out_idx] * scale[:, None]
                lbl_inst[out_idx] = -1  # maps to aux_lbl = 0

        return pts_inst, u_inst, v_inst, inten_inst, lbl_inst, did_scanline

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

        lbl_map = {-1: 0, 0: 1, 1: 2}
        instances = []

        for obj in lbl["pcd"]["objs"]:
            oid = int(obj["id"])
            inst_bool = inst_mask == (oid + 1)
            if not np.any(inst_bool):
                continue

            u_c, v_c, edt_map = compute_edt_anchor(inst_bool)
            r_c = pinhole_ray(u_c, v_c, self.K)
            R_fr = frustum_rotation_from_ray(r_c)

            # Determine supervision regime strictly from label_tier + valid
            has_gt = obj.get("plane_normal") is not None and obj.get("depth_point") is not None
            raw_valid = int(obj["valid"]) if obj.get("valid") is not None else (1 if has_gt else 0)
            label_tier = obj.get("label_tier")

            if label_tier is None:
                # Synthetic v1.3 frame
                if raw_valid == 1 and has_gt:
                    label_tier = "synth_valid"
                    valid_gt = 1.0
                    supervise_reg = 1.0
                    supervise_valid = 1.0
                    supervise_aux = 1.0
                else:
                    label_tier = "synth_invalid"
                    valid_gt = 0.0
                    supervise_reg = 0.0
                    supervise_valid = 1.0
                    supervise_aux = 0.0
            else:
                if label_tier in ("clean_auto", "neighbor_recovered"):
                    assert raw_valid == 1 and has_gt, f"Invalid GT state in {stem}#{oid}: tier={label_tier}"
                    valid_gt = 1.0
                    supervise_reg = 1.0
                    supervise_valid = 1.0
                    supervise_aux = 1.0
                elif label_tier == "invalid_confirmed":
                    valid_gt = 0.0
                    supervise_reg = 0.0
                    supervise_valid = 1.0
                    supervise_aux = 0.0
                elif label_tier == "uncertain_unlabeled":
                    valid_gt = 0.0
                    supervise_reg = 0.0
                    supervise_valid = 0.0
                    supervise_aux = 0.0
                else:
                    raise ValueError(f"Unsupported label_tier '{label_tier}' in {stem}#{oid}")

            if supervise_reg > 0.5:
                n_l = np.array(obj["plane_normal"], dtype=np.float64)
                pc_l = np.array(obj["depth_point"], dtype=np.float64)
                n_cam_gt, pc_cam_gt = transform_plane(n_l, pc_l, self.T_l2c)
                n_cam_gt = normal_orient_toward_cam(n_cam_gt)
                z_c_gt = float(pc_cam_gt[2])
            else:
                n_cam_gt = None
                pc_cam_gt = None
                z_c_gt = None

            sel = in_fov & (mask_at_pt == (oid + 1)) & (pts_cam_all[:, 2] > 0.25)
            sel_idx = np.nonzero(sel)[0]
            pts_inst = pts_cam_all[sel_idx].copy()
            u_inst = u_all[sel_idx].copy()
            v_inst = v_all[sel_idx].copy()
            inten_inst = pts_inten[sel_idx].copy()
            lbl_inst = pts_lbl_raw[sel_idx].copy()

            did_scanline = False
            if (
                self.augment
                and self.enable_geo_aug
                and self.is_real
                and label_tier == "clean_auto"
                and supervise_reg > 0.5
                and len(pts_inst) >= 60
            ):
                pts_inst, u_inst, v_inst, inten_inst, lbl_inst, did_scanline = self._apply_semi_synth_degradation(
                    pts_inst, u_inst, v_inst, inten_inst, lbl_inst, edt_map, n_cam_gt
                )

            if self.augment and not did_scanline and len(pts_inst) > 12 and float(self.rng.random()) < 0.25:
                keep_ratio = float(self.rng.uniform(0.4, 0.9))
                n_keep = max(8, int(len(pts_inst) * keep_ratio))
                keep_sub = self.rng.choice(len(pts_inst), size=n_keep, replace=False)
                pts_inst = pts_inst[keep_sub]
                u_inst = u_inst[keep_sub]
                v_inst = v_inst[keep_sub]
                inten_inst = inten_inst[keep_sub]
                lbl_inst = lbl_inst[keep_sub]

            n_raw = len(pts_inst)
            if n_raw > 0:
                z_vals = pts_inst[:, 2]
                z_p15 = float(np.percentile(z_vals, 15))
                fg_mask = z_vals <= (z_p15 + 0.80)
                z_init = float(np.median(z_vals[fg_mask])) if np.any(fg_mask) else float(np.median(z_vals))
            else:
                z_init = 3.5

            if n_cam_gt is None:
                n_cam_gt = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                z_c_gt = z_init
                pc_cam_gt = z_init * r_c

            pt_feat = np.zeros((self.num_pts, 12), dtype=np.float32)
            pt_uv_grid = np.zeros((self.num_pts, 1, 2), dtype=np.float32)
            pt_valid = np.zeros((self.num_pts,), dtype=np.float32)
            pt_cam_sample = np.zeros((self.num_pts, 3), dtype=np.float32)
            aux_lbl = np.full((self.num_pts,), -100, dtype=np.int64)

            pc_init = z_init * r_c
            if n_raw > 0:
                if n_raw > self.num_pts:
                    z_vals_cur = pts_inst[:, 2]
                    z_p15_cur = float(np.percentile(z_vals_cur, 15))
                    fg_pos = np.nonzero(z_vals_cur <= (z_p15_cur + 0.80))[0]
                    bg_pos = np.nonzero(z_vals_cur > (z_p15_cur + 0.80))[0]
                    max_fg = min(len(fg_pos), int(0.90 * self.num_pts)) if len(bg_pos) > 0 else self.num_pts
                    if max_fg < len(fg_pos):
                        fg_chosen = (
                            self.rng.choice(fg_pos, size=max_fg, replace=False)
                            if self.augment
                            else fg_pos[np.linspace(0, len(fg_pos) - 1, max_fg, dtype=np.int64)]
                        )
                    else:
                        fg_chosen = fg_pos
                    rem = self.num_pts - len(fg_chosen)
                    if rem > 0 and len(bg_pos) > 0:
                        n_bg = min(rem, len(bg_pos))
                        bg_chosen = (
                            self.rng.choice(bg_pos, size=n_bg, replace=False)
                            if self.augment
                            else bg_pos[np.linspace(0, len(bg_pos) - 1, n_bg, dtype=np.int64)]
                        )
                        chosen = np.concatenate([fg_chosen, bg_chosen])
                    else:
                        chosen = fg_chosen
                    n_use = len(chosen)
                else:
                    chosen = np.arange(n_raw, dtype=np.int64)
                    n_use = n_raw

                p_c_pts = pts_inst[chosen].copy()
                if self.augment:
                    p_c_pts += self.rng.normal(0.0, 0.003, size=p_c_pts.shape)

                p_loc = (p_c_pts - pc_init[None, :]) @ R_fr.T
                p_loc_clip = np.clip(p_loc, -2.5, 2.5)
                xl, yl, zl = p_loc_clip[:, 0], p_loc_clip[:, 1], p_loc_clip[:, 2]
                u_sel = u_inst[chosen]
                v_sel = v_inst[chosen]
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
                pt_feat[:n_use, 9] = (inten_inst[chosen] / 100.0).astype(np.float32)
                pt_feat[:n_use, 10] = (edt_vals / 50.0).astype(np.float32)
                pt_feat[:n_use, 11] = 1.0

                pt_uv_grid[:n_use, 0, 0] = (2.0 * (u_sel + 0.5) / self.W - 1.0).astype(np.float32)
                pt_uv_grid[:n_use, 0, 1] = (2.0 * (v_sel + 0.5) / self.H - 1.0).astype(np.float32)
                pt_valid[:n_use] = 1.0
                pt_cam_sample[:n_use] = p_c_pts.astype(np.float32)

                if supervise_aux > 0.5:
                    raw_l = lbl_inst[chosen]
                    aux_lbl[:n_use] = np.array([lbl_map.get(int(val), -100) for val in raw_l], dtype=np.int64)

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
                [2.0 * (gxx + 0.5) / self.W - 1.0, 2.0 * (gyy + 0.5) / self.H - 1.0],
                axis=-1,
            ).astype(np.float32)
            roi_mask = inst_bool[
                np.round(gyy).astype(np.int32),
                np.round(gxx).astype(np.int32),
            ].astype(np.float32)[None, :, :]

            ix0 = int(px0)
            iy0 = int(py0)
            ix1 = min(self.W, max(ix0 + 1, int(np.ceil(px1)) + 1))
            iy1 = min(self.H, max(iy0 + 1, int(np.ceil(py1)) + 1))
            crop_rgb = cv2.resize(
                img_rgb[iy0:iy1, ix0:ix1],
                (self.roi_size, self.roi_size),
                interpolation=cv2.INTER_LINEAR,
            )
            crop_rgb = (crop_rgb - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
            xyzd = np.zeros((self.roi_size, self.roi_size, 4), dtype=np.float32)
            if n_raw > 0:
                u_crop = ((u_inst - ix0) / max(1.0, float(ix1 - ix0)) * self.roi_size).astype(np.int32)
                v_crop = ((v_inst - iy0) / max(1.0, float(iy1 - iy0)) * self.roi_size).astype(np.int32)
                ok_c = (u_crop >= 0) & (u_crop < self.roi_size) & (v_crop >= 0) & (v_crop < self.roi_size)
                pts_c_sel = pts_inst[ok_c]
                p_loc_sel = np.clip((pts_c_sel - pc_init[None, :]) @ R_fr.T, -2.5, 2.5)
                xyzd[v_crop[ok_c], u_crop[ok_c], 0:3] = p_loc_sel.astype(np.float32)
                xyzd[v_crop[ok_c], u_crop[ok_c], 3] = 1.0
            roi_7ch = np.concatenate([crop_rgb, xyzd], axis=-1).transpose(2, 0, 1).astype(np.float32)

            instances.append({
                "stem": stem,
                "obj_id": oid,
                "condition": obj.get("condition", "real"),
                "label_tier": label_tier,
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
                "raw_pts_cam": pts_inst.astype(np.float32) if n_raw > 0 else np.zeros((0, 3), dtype=np.float32),
                "n_cam_gt": n_cam_gt.astype(np.float32),
                "z_c_gt": np.float32(z_c_gt),
                "pc_cam_gt": pc_cam_gt.astype(np.float32),
                "valid_gt": np.float32(valid_gt),
                "supervise_reg": np.float32(supervise_reg),
                "supervise_valid": np.float32(supervise_valid),
                "supervise_aux": np.float32(supervise_aux),
                "has_gt": has_gt,
            })

        return {"stem": stem, "image": img_t, "instances": instances}


def collate_curated_batch(batch: List[Dict]) -> Dict:
    """Collate frames and flatten variable instance lists including curated supervision masks."""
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
        "label_tiers": [x["label_tier"] for x in flat_insts],
        "anchor_2d": stack_np("anchor_2d"),
        "r_c": stack_np("r_c"),
        "R_frustum": stack_np("R_frustum"),
        "z_init": stack_np("z_init"),
        "pt_feat": stack_np("pt_feat"),
        "pt_uv_grid": stack_np("pt_uv_grid"),
        "pt_valid": stack_np("pt_valid"),
        "pt_cam_sample": stack_np("pt_cam_sample"),
        "aux_lbl": stack_np("aux_lbl", dtype=torch.long),
        "roi_grid": stack_np("roi_grid"),
        "roi_mask": stack_np("roi_mask"),
        "roi_7ch": stack_np("roi_7ch"),
        "n_cam_gt": stack_np("n_cam_gt"),
        "z_c_gt": stack_np("z_c_gt"),
        "pc_cam_gt": stack_np("pc_cam_gt"),
        "valid_gt": stack_np("valid_gt"),
        "supervise_reg": stack_np("supervise_reg"),
        "supervise_valid": stack_np("supervise_valid"),
        "supervise_aux": stack_np("supervise_aux"),
        "raw_pts_cam_list": [x["raw_pts_cam"] for x in flat_insts],
    }


def compute_masked_plan2_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict,
    w_normal: float = 10.0,
    w_depth: float = 25.0,
    w_geo: float = 2.0,
    w_valid: float = 0.5,
    w_aux: float = 0.30,
    neg_valid_weight: float = 3.0,
) -> Dict[str, torch.Tensor]:
    """Curated Plan-2 multi-task loss with separate masking for uncertain vs invalid bales."""
    device = preds["n_cam"].device
    valid_gt = batch["valid_gt"].to(device)
    sup_reg = batch["supervise_reg"].to(device) if "supervise_reg" in batch else (valid_gt > 0.5).float()
    sup_val = batch["supervise_valid"].to(device) if "supervise_valid" in batch else torch.ones_like(valid_gt)

    reg_mask = ((valid_gt > 0.5) & (sup_reg > 0.5)).float()
    n_reg = reg_mask.sum().clamp(min=1.0)

    n_gt = batch["n_cam_gt"].to(device)
    z_gt = batch["z_c_gt"].to(device)

    cos_sim = (preds["n_cam"] * n_gt).sum(dim=-1).clamp(-1.0, 1.0)
    l1_n = torch.abs(preds["n_cam"] - n_gt).mean(dim=-1)
    loss_n = (((1.0 - cos_sim) + 0.5 * l1_n) * reg_mask).sum() / n_reg

    loss_z = (F.huber_loss(preds["z_c"], z_gt, reduction="none", delta=0.02) * reg_mask).sum() / n_reg

    pts_cam = batch["pt_cam_sample"].to(device)
    aux_lbl = batch["aux_lbl"].to(device)
    pt_valid = batch["pt_valid"].to(device)
    body_mask = ((aux_lbl == 2) & (pt_valid > 0.5)).float()
    body_cnt = body_mask.sum(dim=1)
    has_body = (body_cnt > 0).float() * reg_mask

    p_c = preds["p_c"].unsqueeze(1)
    n_p = preds["n_cam"].unsqueeze(1)
    pt_dist = torch.abs(((pts_cam - p_c) * n_p).sum(dim=-1))
    inst_geo = (pt_dist * body_mask).sum(dim=1) / body_cnt.clamp(min=1.0)
    loss_geo = (inst_geo * has_body).sum() / has_body.sum().clamp(min=1.0)

    val_mask = (sup_val > 0.5).float()
    bce_raw = F.binary_cross_entropy_with_logits(preds["valid_logit"], valid_gt, reduction="none")
    bce_weight = torch.where(valid_gt < 0.5, neg_valid_weight, 1.0)
    loss_valid = (bce_raw * bce_weight * val_mask).sum() / val_mask.sum().clamp(min=1.0)

    total = w_normal * loss_n + w_depth * loss_z + w_geo * loss_geo + w_valid * loss_valid

    loss_aux = torch.tensor(0.0, device=device)
    if w_aux > 0.0 and "aux_logits" in preds and bool(torch.any(aux_lbl != -100)):
        loss_aux = F.cross_entropy(preds["aux_logits"], aux_lbl, ignore_index=-100)
        total = total + w_aux * loss_aux

    return {
        "total": total,
        "loss_n": loss_n.detach(),
        "loss_z": loss_z.detach(),
        "loss_geo": loss_geo.detach(),
        "loss_valid": loss_valid.detach(),
        "loss_aux": loss_aux.detach(),
    }


class MixedRealSynthDataset(Dataset):
    """Epoch-shuffled mixture of repeated curated real frames and synthetic replay frames."""

    def __init__(
        self,
        real_train_ds: CuratedBaleDataset,
        synth_train_ds: CuratedBaleDataset,
        real_repeat: int = 3,
        synth_per_epoch: int = 120,
        base_seed: int = 42,
    ):
        self.real_ds = real_train_ds
        self.synth_ds = synth_train_ds
        self.real_repeat = real_repeat
        self.synth_per_epoch = min(synth_per_epoch, len(synth_train_ds))
        self.base_seed = base_seed
        self.epoch = 0
        self.schedule: List[Tuple[str, int]] = []
        self.set_epoch(0)

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)
        rng = np.random.default_rng(self.base_seed + self.epoch)
        items: List[Tuple[str, int]] = []
        n_real = len(self.real_ds)
        for _ in range(self.real_repeat):
            for idx in range(n_real):
                items.append(("real", idx))
        if self.synth_per_epoch > 0 and len(self.synth_ds) > 0:
            synth_idx = rng.choice(len(self.synth_ds), size=self.synth_per_epoch, replace=False)
            for idx in synth_idx:
                items.append(("synth", int(idx)))
        perm = rng.permutation(len(items))
        self.schedule = [items[i] for i in perm]

    def __len__(self) -> int:
        return len(self.schedule)

    def __getitem__(self, idx: int) -> Dict:
        src, sub_idx = self.schedule[idx]
        if src == "real":
            return self.real_ds[sub_idx]
        return self.synth_ds[sub_idx]


def worker_init_fn(worker_id: int) -> None:
    """Reseed per-worker numpy RNGs so DataLoader workers produce distinct augmentations."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    ds = info.dataset
    seed_offset = int(info.seed % (2**31 - 1)) + worker_id * 1009
    if hasattr(ds, "real_ds") and hasattr(ds.real_ds, "rng"):
        ds.real_ds.rng = np.random.default_rng(seed_offset + 17)
    if hasattr(ds, "synth_ds") and hasattr(ds.synth_ds, "rng"):
        ds.synth_ds.rng = np.random.default_rng(seed_offset + 31)
    if hasattr(ds, "rng"):
        ds.rng = np.random.default_rng(seed_offset + 7)
