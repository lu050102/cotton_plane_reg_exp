"""One-click dataset preparation from a single v1.3 vendor delivery .zip file.

Turns the raw delivery zip (e.g., 天津大学&整数智能-棉包平面融合标注第一批数据交付文件-26.12.19.zip)
directly into ready-to-train datasets under data/:
  - data/vendor_batch1_500_shared/     (images/, masks/, pcd/, calib/, recenter_audit.csv)
  - data/vendor_batch1_500_raw/        (labels/ with original 3D planes, ray-aligned depth_point, splits.json)
  - data/vendor_batch1_500_recentered/ (labels/ with gated median-recentered planes, ray-aligned depth_point, splits.json)

Works on both Linux and Windows (gracefully falls back to directory copy/junction if symlinks lack privileges).
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.geometry import (
    compute_edt_anchor,
    normal_orient_toward_cam,
    pinhole_ray,
    transform_plane,
)
from src.real_dataset import CuratedBaleDataset

# Fixed episode split matching our benchmark (zero cross-episode leakage)
KNOWN_EPISODE_SPLIT = {
    "clamp_agv_old_01_20261201_153138_002": "train",
    "clamp_agv_old_01_20261201_153217_004": "train",
    "clamp_agv_old_01_20261201_153313_005": "train",
    "clamp_agv_old_01_20261201_153430_007": "train",
    "clamp_agv_old_01_20261201_153518_010": "train",
    "clamp_agv_old_01_20261201_153603_012": "train",
    "clamp_agv_old_01_20261201_153623_013": "train",
    "clamp_agv_old_01_20261201_153355_006": "val",
    "clamp_agv_old_01_20261201_153449_008": "val",
    "clamp_agv_old_01_20261201_153200_003": "test",
    "clamp_agv_old_01_20261201_153506_009": "test",
    "clamp_agv_old_01_20261201_153546_011": "test",
}


def read_pcd_binary(raw_bytes: bytes) -> np.ndarray:
    idx = raw_bytes.find(b"DATA binary\n")
    if idx >= 0:
        hdr_end = idx + len(b"DATA binary\n")
    else:
        idx = raw_bytes.find(b"DATA binary\r\n")
        hdr_end = idx + len(b"DATA binary\r\n")
    hdr = raw_bytes[:hdr_end].decode("ascii", errors="replace")
    n_pts = int([l.split()[1] for l in hdr.splitlines() if l.startswith("POINTS ")][0])
    dt = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("intensity", "<f4"), ("point_label", "<i4"), ("point_instance_id", "<i4"),
    ])
    return np.frombuffer(raw_bytes, dtype=dt, offset=hdr_end, count=n_pts)


def link_or_copy_dir(src: str, dst: str) -> None:
    if os.path.islink(dst):
        os.unlink(dst)
    elif os.path.exists(dst):
        shutil.rmtree(dst)
    try:
        os.symlink(os.path.abspath(src), dst, target_is_directory=True)
    except OSError:
        # Windows without Developer Mode / Admin privilege: fall back to copytree
        shutil.copytree(src, dst)


def ray_align_obj(obj: dict, inst_mask_640: np.ndarray, K: np.ndarray, T_l2c: np.ndarray, T_c2l: np.ndarray) -> None:
    """Slide depth_point strictly within its 3D plane onto the 640x360 EDT mask ray r_c (0 change to plane eq)."""
    oid = int(obj["id"])
    has_gt = obj.get("plane_normal") is not None and obj.get("depth_point") is not None
    raw_valid = obj.get("valid")
    if raw_valid == 1 and has_gt:
        obj["label_tier"] = "clean_auto"
        n_l = np.asarray(obj["plane_normal"], dtype=np.float64)
        n_l = n_l / (np.linalg.norm(n_l) + 1e-12)
        pc_l = np.asarray(obj["depth_point"], dtype=np.float64)
        n_c, pc_c = transform_plane(n_l, pc_l, T_l2c)
        n_c = normal_orient_toward_cam(n_c)
        inst_bool = inst_mask_640 == (oid + 1)
        if np.any(inst_bool):
            u_c, v_c, _ = compute_edt_anchor(inst_bool)
            r_c = pinhole_ray(u_c, v_c, K)
            denom = float(np.dot(n_c, r_c))
            if abs(denom) > 1e-4:
                z_ray = float(np.dot(n_c, pc_c)) / denom
                if 0.2 < z_ray < 30.0:
                    pc_c_ray = z_ray * r_c
                    pc_l_ray = T_c2l[:3, :3] @ pc_c_ray + T_c2l[:3, 3]
                    obj["depth_point"] = [float(pc_l_ray[0]), float(pc_l_ray[1]), float(pc_l_ray[2])]
                    obj["plane_normal"] = [float(n_l[0]), float(n_l[1]), float(n_l[2])]
    else:
        obj["label_tier"] = "invalid_confirmed"
        obj["valid"] = 0


def assign_splits(frames_list: list) -> dict:
    ep_to_frames = collections.defaultdict(list)
    for item in frames_list:
        ep_to_frames[item["source_episode"]].append(item["frame_id"])

    ep_to_split = {}
    unknown_eps = []
    for ep in sorted(ep_to_frames.keys()):
        if ep in KNOWN_EPISODE_SPLIT:
            ep_to_split[ep] = KNOWN_EPISODE_SPLIT[ep]
        else:
            unknown_eps.append(ep)

    # Deterministic 70/10/20 episode split for any new future episodes
    for idx, ep in enumerate(unknown_eps):
        mod = idx % 10
        if mod < 7:
            ep_to_split[ep] = "train"
        elif mod == 7:
            ep_to_split[ep] = "val"
        else:
            ep_to_split[ep] = "test"

    splits = {
        "train": [], "val": [], "test": [],
        "episode_map": {},
        "split_episodes": {"train": [], "val": [], "test": []},
    }
    ep_seen = {"train": set(), "val": set(), "test": set()}
    for item in frames_list:
        stem = item["frame_id"]
        ep = item["source_episode"]
        sp = ep_to_split[ep]
        splits[sp].append(stem)
        splits["episode_map"][stem] = ep
        ep_seen[sp].add(ep)
    for sp in ("train", "val", "test"):
        splits[sp] = sorted(splits[sp])
        splits["split_episodes"][sp] = sorted(ep_seen[sp])
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click prepare cotton_plane_reg datasets from vendor .zip")
    parser.add_argument("--zip-path", required=True, help="Path to vendor delivery .zip")
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "data"), help="Target data/ directory")
    parser.add_argument("--min-body-pts", type=int, default=15, help="Min label==1 pts for gated median recentering")
    args = parser.parse_args()

    if not os.path.isfile(args.zip_path):
        raise FileNotFoundError(f"找不到压缩包: {args.zip_path}")

    t0 = time.time()
    shared_dir = os.path.join(args.data_root, "vendor_batch1_500_shared")
    ds_raw = os.path.join(args.data_root, "vendor_batch1_500_raw")
    ds_rec = os.path.join(args.data_root, "vendor_batch1_500_recentered")

    for d in (
        os.path.join(shared_dir, "images"),
        os.path.join(shared_dir, "masks"),
        os.path.join(shared_dir, "pcd"),
        os.path.join(shared_dir, "calib"),
        os.path.join(ds_raw, "labels"),
        os.path.join(ds_rec, "labels"),
    ):
        os.makedirs(d, exist_ok=True)

    print(f"[1/4] 正在读取并解压压缩包: {args.zip_path}", flush=True)
    with zipfile.ZipFile(args.zip_path, "r") as z:
        info_map = {}
        for info in z.infolist():
            if info.is_dir():
                continue
            fn = info.filename
            try:
                if not (info.flag_bits & 0x800):
                    fn = fn.encode("cp437").decode("gbk")
            except Exception:
                pass
            info_map[fn.replace("\\", "/")] = info

        # Extract images, masks, pcd, calib, metadata
        for fn, info in info_map.items():
            base = os.path.basename(fn)
            if "/images/" in fn and base.endswith((".png", ".jpg")):
                out_p = os.path.join(shared_dir, "images", base)
                if not os.path.exists(out_p):
                    with open(out_p, "wb") as f:
                        f.write(z.read(info))
            elif "/masks/" in fn and base.endswith(".png"):
                with open(os.path.join(shared_dir, "masks", base), "wb") as f:
                    f.write(z.read(info))
            elif "/pcd/" in fn and base.endswith(".pcd"):
                with open(os.path.join(shared_dir, "pcd", base), "wb") as f:
                    f.write(z.read(info))
            elif base == "camera_lidar_calib.json":
                with open(os.path.join(shared_dir, "calib", base), "wb") as f:
                    f.write(z.read(info))
            elif base in ("frame_mapping.json", "summary.json"):
                with open(os.path.join(shared_dir, base), "wb") as f:
                    f.write(z.read(info))

        # Load calibration for 640x360 EDT ray alignment
        calib = json.load(open(os.path.join(shared_dir, "calib", "camera_lidar_calib.json"), "r", encoding="utf-8"))
        W, H = 640, 360
        K = np.array(calib["camera"]["cam_K"], dtype=np.float64)
        K[0, :] *= float(W) / float(calib["camera"]["width"])
        K[1, :] *= float(H) / float(calib["camera"]["height"])
        T_l2c = np.array(calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)
        T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)

        label_fns = sorted([fn for fn in info_map if "/labels/" in fn and fn.endswith(".json")])
        pcd_by_base = {os.path.basename(fn): info_map[fn] for fn in info_map if "/pcd/" in fn and fn.endswith(".pcd")}
        print(f"[2/4] 正在处理 {len(label_fns)} 帧标注（原始版 + 居中修正版 + 2D射线锚点对齐）...", flush=True)

        audit_rows = []
        p50_before_all, p50_after_all = [], []
        applied_cnt = 0

        for idx_f, lfn in enumerate(label_fns):
            base = os.path.basename(lfn)
            stem = os.path.splitext(base)[0]
            raw_json = json.loads(z.read(info_map[lfn]).decode("utf-8"))
            rec_json = json.loads(json.dumps(raw_json))

            arr = read_pcd_binary(z.read(pcd_by_base[raw_json["pcd"]["name"]]))
            j_pl, j_pid = arr["point_label"], arr["point_instance_id"]
            xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)

            valid_mask = j_pid >= 0
            pids_pos = j_pid[valid_mask]
            idx_pos = np.nonzero(valid_mask)[0]
            order = np.argsort(pids_pos, kind="mergesort")
            uniq_ids, start_idx = np.unique(pids_pos[order], return_index=True)
            end_idx = np.append(start_idx[1:], len(pids_pos))
            pt_map = {int(uid): idx_pos[order][s:e] for uid, s, e in zip(uniq_ids, start_idx, end_idx)}

            msk = cv2.imread(os.path.join(shared_dir, "masks", f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED)
            msk_640 = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST) if (msk.shape[1], msk.shape[0]) != (W, H) else msk

            for obj_raw, obj_rec in zip(raw_json["pcd"]["objs"], rec_json["pcd"]["objs"]):
                oid = obj_rec["id"]
                v = obj_rec.get("valid")
                pts_idx = pt_map.get(oid, np.empty(0, dtype=np.int64))
                idx1 = pts_idx[j_pl[pts_idx] == 1] if len(pts_idx) else np.empty(0, dtype=np.int64)
                idx0 = pts_idx[j_pl[pts_idx] == 0] if len(pts_idx) else np.empty(0, dtype=np.int64)
                n1, n0 = int(len(idx1)), int(len(idx0))

                if v == 1 and obj_rec.get("plane_normal") is not None and obj_rec.get("depth_point") is not None and n1 > 0:
                    n_unit = np.asarray(obj_rec["plane_normal"], dtype=np.float64)
                    n_unit = n_unit / (np.linalg.norm(n_unit) + 1e-12)
                    pc = np.asarray(obj_rec["depth_point"], dtype=np.float64)
                    sd_mm = ((xyz[idx1] - pc[None, :]) @ n_unit) * 1000.0
                    med_b = float(np.median(sd_mm))
                    p50_b = float(np.median(np.abs(sd_mm)))
                    p50_cand = float(np.median(np.abs(sd_mm - med_b)))

                    applied, skip_reason, delta_mm, med_a, p50_a = 0, "", 0.0, med_b, p50_b
                    if n1 < args.min_body_pts:
                        skip_reason = f"sparse_lt_{args.min_body_pts}"
                    elif p50_cand < p50_b:
                        pc_new = pc + (med_b / 1000.0) * n_unit
                        obj_rec["depth_point"] = [float(pc_new[0]), float(pc_new[1]), float(pc_new[2])]
                        applied, delta_mm, med_a, p50_a = 1, med_b, 0.0, p50_cand
                        applied_cnt += 1
                    else:
                        skip_reason = "p50_not_improved"

                    p50_before_all.append(p50_b)
                    p50_after_all.append(p50_a)
                    audit_rows.append([base, oid, 1, n1, n0, applied, skip_reason, round(delta_mm, 3), round(med_b, 3), round(med_a, 3), round(p50_b, 3), round(p50_a, 3)])
                else:
                    audit_rows.append([base, oid, "null" if v is None else v, n1, n0, 0, "not_valid_1", 0.0, "", "", "", ""])

                ray_align_obj(obj_raw, msk_640, K, T_l2c, T_c2l)
                ray_align_obj(obj_rec, msk_640, K, T_l2c, T_c2l)

            with open(os.path.join(ds_raw, "labels", base), "w", encoding="utf-8") as f:
                json.dump(raw_json, f, ensure_ascii=False, separators=(",", ":"))
            with open(os.path.join(ds_rec, "labels", base), "w", encoding="utf-8") as f:
                json.dump(rec_json, f, ensure_ascii=False, separators=(",", ":"))

            if (idx_f + 1) % 100 == 0 or (idx_f + 1) == len(label_fns):
                print(f"  进度: {idx_f + 1}/{len(label_fns)} 帧", flush=True)

    # Save audit CSV
    with open(os.path.join(shared_dir, "recenter_audit.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "obj_id", "valid", "n_pts_1", "n_pts_0", "applied", "skip_reason", "delta_mm", "med_before_mm", "med_after_mm", "p50_before_mm", "p50_after_mm"])
        w.writerows(audit_rows)

    print("[3/4] 正在链接目录并按 Episode 生成零泄漏 train/val/test 划分...", flush=True)
    fm = json.load(open(os.path.join(shared_dir, "frame_mapping.json"), "r", encoding="utf-8"))
    splits = assign_splits(fm["frames"])
    for ds_dir in (ds_raw, ds_rec):
        for sub in ("images", "masks", "pcd", "calib"):
            link_or_copy_dir(os.path.join(shared_dir, sub), os.path.join(ds_dir, sub))
        with open(os.path.join(ds_dir, "splits.json"), "w", encoding="utf-8") as f:
            json.dump(splits, f, ensure_ascii=False, indent=2)

    print("[4/4] 正在用 CuratedBaleDataset 冒烟检查数据读取...", flush=True)
    for sp in ("train", "val", "test"):
        ds = CuratedBaleDataset(ds_rec, split=sp, augment=False, is_real=True)
        s0 = ds[0]
        print(f"  [OK] recentered/{sp:5s}: {len(ds):3d} 帧 (样例帧 {s0['stem']} 含 {len(s0['instances'])} 个棉包)")

    print(
        f"\n全部准备完成 ({time.time() - t0:.1f}s)！\n"
        f"  居中修正: 共居中 {applied_cnt} 个实例，主体贴合误差中位数 {np.median(p50_before_all):.2f} mm -> {np.median(p50_after_all):.2f} mm\n"
        f"  数据划分: train={len(splits['train'])} 帧 / val={len(splits['val'])} 帧 / test={len(splits['test'])} 帧\n"
        f"  输出目录: {ds_rec}"
    )


if __name__ == "__main__":
    main()
