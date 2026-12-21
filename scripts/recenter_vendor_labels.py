"""Gated per-instance normal-axis median recentering for v1.3 vendor-labeled cotton-bale zips.

Keeps vendor plane_normal and point labels strictly untouched; shifts depth_point along
plane_normal to the median of point_label==1 body points ONLY when:
  1. valid == 1
  2. n_pts(point_label == 1) >= min_body_pts (default 15)
  3. Post-shift p50(|signed_d|) strictly improves over pre-shift p50(|signed_d|)

Outputs both verbatim labels_raw/ and cleaned labels_recentered/, plus audit CSV & manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import zipfile

import numpy as np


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


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean front-envelope depth bias in v1.3 vendor annotation zip.")
    parser.add_argument("--zip-path", required=True, help="Path to read-only vendor delivery .zip")
    parser.add_argument("--out-dir", required=True, help="Output directory for labels_raw/ and labels_recentered/")
    parser.add_argument("--min-body-pts", type=int, default=15, help="Minimum label==1 body points to apply shift")
    args = parser.parse_args()

    t0 = time.time()
    out_root = args.out_dir
    for sub in ("labels_raw", "labels_recentered", "calib", "masks"):
        os.makedirs(os.path.join(out_root, sub), exist_ok=True)

    src_sha256 = file_sha256(args.zip_path)
    audit_rows = []
    stats = {
        "total_frames": 0, "total_instances": 0, "valid_1_instances": 0,
        "valid_null_instances": 0, "valid_0_instances": 0,
        "applied_count": 0, "skipped_sparse": 0, "skipped_no_p50_improvement": 0,
    }
    p50_before_all, p50_after_all = [], []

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
            info_map[fn] = info

        for fn, info in info_map.items():
            base = os.path.basename(fn)
            if base == "camera_lidar_calib.json":
                open(os.path.join(out_root, "calib", base), "wb").write(z.read(info))
            elif base in ("frame_mapping.json", "summary.json"):
                open(os.path.join(out_root, base), "wb").write(z.read(info))
            elif "/masks/" in fn and base.endswith(".png"):
                open(os.path.join(out_root, "masks", base), "wb").write(z.read(info))

        label_fns = sorted([fn for fn in info_map if "/labels/" in fn and fn.endswith(".json")])
        pcd_by_base = {os.path.basename(fn): info_map[fn] for fn in info_map if "/pcd/" in fn and fn.endswith(".pcd")}
        stats["total_frames"] = len(label_fns)

        for lfn in label_fns:
            base = os.path.basename(lfn)
            raw_bytes = z.read(info_map[lfn])
            open(os.path.join(out_root, "labels_raw", base), "wb").write(raw_bytes)

            data = json.loads(raw_bytes.decode("utf-8"))
            arr = read_pcd_binary(z.read(pcd_by_base[data["pcd"]["name"]]))
            j_pl, j_pid = arr["point_label"], arr["point_instance_id"]
            xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)

            valid_mask = j_pid >= 0
            pids_pos = j_pid[valid_mask]
            idx_pos = np.nonzero(valid_mask)[0]
            order = np.argsort(pids_pos, kind="mergesort")
            uniq_ids, start_idx = np.unique(pids_pos[order], return_index=True)
            end_idx = np.append(start_idx[1:], len(pids_pos))
            pt_map = {int(uid): idx_pos[order][s:e] for uid, s, e in zip(uniq_ids, start_idx, end_idx)}

            for obj in data["pcd"]["objs"]:
                stats["total_instances"] += 1
                oid = obj["id"]
                v = obj.get("valid")
                pts_idx = pt_map.get(oid, np.empty(0, dtype=np.int64))
                idx1 = pts_idx[j_pl[pts_idx] == 1] if len(pts_idx) else np.empty(0, dtype=np.int64)
                idx0 = pts_idx[j_pl[pts_idx] == 0] if len(pts_idx) else np.empty(0, dtype=np.int64)
                n1, n0 = int(len(idx1)), int(len(idx0))

                if v is None:
                    stats["valid_null_instances"] += 1
                    audit_rows.append([base, oid, "null", n1, n0, 0, "valid_null", 0.0, "", "", "", ""])
                    continue
                if v == 0:
                    stats["valid_0_instances"] += 1
                    audit_rows.append([base, oid, 0, n1, n0, 0, "valid_0", 0.0, "", "", "", ""])
                    continue

                stats["valid_1_instances"] += 1
                n_unit = np.asarray(obj["plane_normal"], dtype=np.float64)
                n_unit = n_unit / (np.linalg.norm(n_unit) + 1e-12)
                pc = np.asarray(obj["depth_point"], dtype=np.float64)
                sd_mm = ((xyz[idx1] - pc[None, :]) @ n_unit) * 1000.0
                med_b = float(np.median(sd_mm))
                p50_b = float(np.median(np.abs(sd_mm)))
                p50_cand = float(np.median(np.abs(sd_mm - med_b)))

                applied, skip_reason, delta_mm, med_a, p50_a = 0, "", 0.0, med_b, p50_b
                if n1 < args.min_body_pts:
                    stats["skipped_sparse"] += 1
                    skip_reason = f"sparse_lt_{args.min_body_pts}"
                elif p50_cand < p50_b:
                    pc_new = pc + (med_b / 1000.0) * n_unit
                    obj["depth_point"] = [float(pc_new[0]), float(pc_new[1]), float(pc_new[2])]
                    applied, delta_mm, med_a, p50_a = 1, med_b, 0.0, p50_cand
                    stats["applied_count"] += 1
                else:
                    stats["skipped_no_p50_improvement"] += 1
                    skip_reason = "p50_not_improved"

                p50_before_all.append(p50_b)
                p50_after_all.append(p50_a)
                audit_rows.append([base, oid, 1, n1, n0, applied, skip_reason, round(delta_mm, 3), round(med_b, 3), round(med_a, 3), round(p50_b, 3), round(p50_a, 3)])

            with open(os.path.join(out_root, "labels_recentered", base), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, separators=(",", ":"))

    with open(os.path.join(out_root, "recenter_audit.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "obj_id", "valid", "n_pts_1", "n_pts_0", "applied", "skip_reason", "delta_mm", "med_before_mm", "med_after_mm", "p50_before_mm", "p50_after_mm"])
        w.writerows(audit_rows)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_zip_sha256": src_sha256,
        "counts": stats,
        "p50_before_median_mm": round(float(np.median(p50_before_all)), 3),
        "p50_after_median_mm": round(float(np.median(p50_after_all)), 3),
    }
    with open(os.path.join(out_root, "recenter_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Done in {time.time() - t0:.1f}s: {json.dumps(manifest, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
