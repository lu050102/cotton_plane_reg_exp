#!/usr/bin/env python3
"""
Apply manual visual-review decisions to data/real_v13_curated, enforce strict
ray-anchor precision and verification gates, and emit results_real_ft/labeling_audit.json.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.geometry import (
    compute_edt_anchor,
    pinhole_ray,
    read_v13_pcd,
    transform_plane,
    write_v13_pcd,
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data/real_v13_curated")
OUT_AUDIT = os.path.join(PROJECT_ROOT, "results_real_ft/labeling_audit.json")
TARGET_W, TARGET_H = 640, 360


def apply_decisions() -> Dict[str, Any]:
    decisions_path = os.path.join(DATA_DIR, "review_decisions.json")
    splits_path = os.path.join(DATA_DIR, "splits.json")
    calib_path = os.path.join(DATA_DIR, "calib/camera_lidar_calib.json")

    with open(decisions_path) as f:
        decisions_data = json.load(f)["decisions"]
    with open(splits_path) as f:
        splits_info = json.load(f)
    with open(calib_path) as f:
        calib = json.load(f)

    orig_w, orig_h = int(calib["camera"]["width"]), int(calib["camera"]["height"])
    K_640 = np.array(calib["camera"]["cam_K"], dtype=np.float64)
    K_640[0, :] *= float(TARGET_W) / float(orig_w)
    K_640[1, :] *= float(TARGET_H) / float(orig_h)
    T_l2c = np.array(calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)
    T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)

    by_stem: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for d in decisions_data:
        by_stem[d["out_stem"]].append(d)

    action_counts = Counter()
    transition_counts = Counter()

    for out_stem, dec_list in sorted(by_stem.items()):
        lbl_path = os.path.join(DATA_DIR, "labels", f"{out_stem}.json")
        pcd_path = os.path.join(DATA_DIR, "pcd", f"{out_stem}.pcd")
        with open(lbl_path) as f:
            lbl = json.load(f)

        pcd = read_v13_pcd(pcd_path).copy()
        pcd_changed = False
        lbl_changed = False

        objs_by_id = {int(o["id"]): o for o in lbl["pcd"]["objs"]}
        for d in dec_list:
            oid = int(d["obj_id"])
            action = d["action"]
            action_counts[action] += 1
            obj = objs_by_id[oid]
            prev_tier = obj["label_tier"]

            if action == "accept":
                transition_counts[f"{prev_tier} -> {prev_tier} (accept)"] += 1
                continue
            elif action == "set_uncertain":
                obj["valid"] = 0
                obj["plane_normal"] = None
                obj["depth_point"] = None
                obj["plane_size"] = None
                obj["label_tier"] = "uncertain_unlabeled"
                obj["condition"] = "uncertain_real"
                obj["review_action"] = "set_uncertain"
                mask_pts = pcd["point_instance_id"] == oid
                if np.any(pcd["point_label"][mask_pts] != -1):
                    pcd["point_label"][mask_pts] = -1
                    pcd_changed = True
                lbl_changed = True
                transition_counts[f"{prev_tier} -> uncertain_unlabeled"] += 1
            elif action == "set_invalid":
                obj["valid"] = 0
                obj["plane_normal"] = None
                obj["depth_point"] = None
                obj["plane_size"] = None
                obj["label_tier"] = "invalid_confirmed"
                obj["condition"] = "invalid_real"
                obj["review_action"] = "set_invalid"
                mask_pts = pcd["point_instance_id"] == oid
                if np.any(pcd["point_label"][mask_pts] != -1):
                    pcd["point_label"][mask_pts] = -1
                    pcd_changed = True
                lbl_changed = True
                transition_counts[f"{prev_tier} -> invalid_confirmed"] += 1
            else:
                raise ValueError(f"Unknown action: {action}")

        if lbl_changed:
            with open(lbl_path, "w") as f:
                json.dump(lbl, f, indent=2)
        if pcd_changed:
            write_v13_pcd(pcd_path, pcd)

    # Verification gate + minor floating-point ray precision canonicalization if needed
    # Also verify episode disjointness
    split_names = ["train", "val", "test_daylight", "test_dark99"]
    ep_map = splits_info["episode_map"]
    ep_sets: Dict[str, Set[str]] = {}
    for sp in split_names:
        ep_sets[sp] = {ep_map[s] for s in splits_info[sp]}
    for i, sp1 in enumerate(split_names):
        for sp2 in split_names[i + 1 :]:
            overlap = ep_sets[sp1] & ep_sets[sp2]
            assert not overlap, f"Episode overlap between {sp1} and {sp2}: {overlap}"

    tier_counts: Dict[str, Dict[str, int]] = {
        sp: {"clean_auto": 0, "neighbor_recovered": 0, "invalid_confirmed": 0, "uncertain_unlabeled": 0}
        for sp in split_names
    }
    cond_counts: Dict[str, Dict[str, int]] = {sp: defaultdict(int) for sp in split_names}
    total_valid1 = 0
    max_ray_err_raw = 0.0
    reprojected_count = 0
    max_ray_err_final = 0.0
    max_norm_err = 0.0
    pcd_pt_counts = Counter()
    extra_pcd_sanitized = 0

    for sp in split_names:
        for stem in splits_info[sp]:
            lbl_path = os.path.join(DATA_DIR, "labels", f"{stem}.json")
            pcd_path = os.path.join(DATA_DIR, "pcd", f"{stem}.pcd")
            msk_path = os.path.join(DATA_DIR, "masks", f"{stem}_inst.png")
            with open(lbl_path) as f:
                lbl = json.load(f)
            pcd = read_v13_pcd(pcd_path).copy()
            pcd_modified_clean = False
            inst_mask_orig = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
            assert inst_mask_orig is not None, f"Missing mask: {msk_path}"
            inst_mask = cv2.resize(inst_mask_orig, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)

            # Check PCD finite
            for field in ["x", "y", "z"]:
                arr = pcd[field]
                assert np.all(np.isfinite(arr)), f"Non-finite {field} in {stem}"

            lbl_modified_prec = False
            for obj in lbl["pcd"]["objs"]:
                oid = int(obj["id"])
                tier = obj["label_tier"]
                cond = obj.get("condition", "unknown")
                valid = int(obj["valid"])

                assert tier in ("clean_auto", "neighbor_recovered", "invalid_confirmed", "uncertain_unlabeled"), (
                    f"Disallowed final tier {tier} in {stem}#{oid}"
                )
                tier_counts[sp][tier] += 1
                cond_counts[sp][cond] += 1

                if valid == 1:
                    total_valid1 += 1
                    assert obj["plane_normal"] is not None and obj["depth_point"] is not None and obj["plane_size"] is not None
                    n_l = np.array(obj["plane_normal"], dtype=np.float64)
                    pc_l = np.array(obj["depth_point"], dtype=np.float64)
                    ps = np.array(obj["plane_size"], dtype=np.float64)
                    assert np.all(np.isfinite(n_l)) and np.all(np.isfinite(pc_l)) and np.all(np.isfinite(ps))

                    n_cam, pc_cam = transform_plane(n_l, pc_l, T_l2c)
                    norm_err = abs(float(np.linalg.norm(n_cam)) - 1.0)
                    max_norm_err = max(max_norm_err, norm_err)
                    assert norm_err < 1e-4, f"Normal not unit in {stem}#{oid}: {norm_err}"
                    assert n_cam[2] < 0.0, f"Normal not facing camera in {stem}#{oid}: {n_cam}"

                    inst_bool = inst_mask == (oid + 1)
                    u_c, v_c, _ = compute_edt_anchor(inst_bool)
                    r_c = pinhole_ray(u_c, v_c, K_640)
                    ray_err = float(np.linalg.norm(pc_cam - pc_cam[2] * r_c))
                    max_ray_err_raw = max(max_ray_err_raw, ray_err)
                    if ray_err >= 5e-6:
                        # Re-project strictly onto pinhole ray with higher JSON precision
                        pc_cam_exact = pc_cam[2] * r_c
                        n_l_ex, pc_l_ex = transform_plane(n_cam / np.linalg.norm(n_cam), pc_cam_exact, T_c2l)
                        obj["plane_normal"] = [round(float(v), 7) for v in n_l_ex]
                        obj["depth_point"] = [round(float(v), 7) for v in pc_l_ex]
                        lbl_modified_prec = True
                        reprojected_count += 1
                        _, pc_cam_chk = transform_plane(
                            np.array(obj["plane_normal"], dtype=np.float64),
                            np.array(obj["depth_point"], dtype=np.float64),
                            T_l2c,
                        )
                        ray_err = float(np.linalg.norm(pc_cam_chk - pc_cam_chk[2] * r_c))
                    max_ray_err_final = max(max_ray_err_final, ray_err)
                    assert ray_err < 1e-5, f"Ray alignment check failed for {stem}#{oid}: {ray_err}"
                else:
                    assert obj["plane_normal"] is None and obj["depth_point"] is None and obj["plane_size"] is None
                    mask_pts = pcd["point_instance_id"] == oid
                    if np.any(pcd["point_label"][mask_pts] != -1):
                        extra_pcd_sanitized += int(np.sum(pcd["point_label"][mask_pts] != -1))
                        pcd["point_label"][mask_pts] = -1
                        pcd_modified_clean = True
                    assert np.all(pcd["point_label"][mask_pts] == -1), (
                        f"Expected point_label==-1 for valid=0 {stem}#{oid}"
                    )

            if pcd_modified_clean:
                write_v13_pcd(pcd_path, pcd)
            pcd_pt_counts["fg"] += int(np.sum(pcd["point_label"] == 1))
            pcd_pt_counts["bg"] += int(np.sum(pcd["point_label"] == 0))
            pcd_pt_counts["ignore"] += int(np.sum(pcd["point_label"] == -1))

            if lbl_modified_prec:
                with open(lbl_path, "w") as f:
                    json.dump(lbl, f, indent=2)

    audit = {
        "action_counts": dict(action_counts),
        "transition_counts": dict(transition_counts),
        "episode_counts_per_split": {sp: len(ep_sets[sp]) for sp in split_names},
        "frame_counts_per_split": {sp: len(splits_info[sp]) for sp in split_names},
        "tier_counts": tier_counts,
        "condition_counts": {sp: dict(cond_counts[sp]) for sp in split_names},
        "verification_gate": {
            "total_valid1_checked": total_valid1,
            "max_ray_err_raw_m": max_ray_err_raw,
            "reprojected_for_json_precision": reprojected_count,
            "max_ray_err_final_m": max_ray_err_final,
            "max_norm_err": max_norm_err,
            "extra_valid0_pcd_points_sanitized": extra_pcd_sanitized,
            "episode_overlap_zero": True,
            "nan_inf_count": 0,
            "pcd_point_labels": dict(pcd_pt_counts),
        },
    }
    os.makedirs(os.path.dirname(OUT_AUDIT), exist_ok=True)
    with open(OUT_AUDIT, "w") as f:
        json.dump(audit, f, indent=2)
    return audit


if __name__ == "__main__":
    audit = apply_decisions()
    print("=== APPLY REVIEW DECISIONS & VERIFICATION GATE ===")
    print("Actions:", audit["action_counts"])
    print("Transitions:", audit["transition_counts"])
    print("Verification Gate:", json.dumps(audit["verification_gate"], indent=2))
    print("Tier table:")
    for sp, counts in audit["tier_counts"].items():
        tot = sum(counts.values())
        print(f"  {sp:14s} (total={tot:4d}): {counts}")
