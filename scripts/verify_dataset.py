#!/usr/bin/env python3
"""Verify synthetic v1.3 dataset integrity & render 4 sample visual inspection panels."""

import json
import os
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.geometry import pinhole_ray, read_v13_pcd, transform_plane

DATA_DIR = os.path.join(ROOT, "data/bale_v13_synth")
with open(os.path.join(DATA_DIR, "calib/camera_lidar_calib.json")) as f:
    calib = json.load(f)
K = np.array(calib["camera"]["cam_K"], dtype=np.float64)
T_l2c = np.array(calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)

with open(os.path.join(DATA_DIR, "splits.json")) as f:
    splits = json.load(f)

max_pc_err = 0.0
body_res_list = []
bulge_res_list = []
cond_counts = {}
valid_counts = {0: 0, 1: 0}

all_stems = splits["train"] + splits["val"] + splits["test"]
assert len(set(all_stems)) == 450

for stem in all_stems:
    pcd = read_v13_pcd(os.path.join(DATA_DIR, "pcd", f"{stem}.pcd"))
    assert not np.isnan(pcd["x"]).any()
    assert not np.isnan(pcd["y"]).any()
    assert not np.isnan(pcd["z"]).any()
    with open(os.path.join(DATA_DIR, "labels", f"{stem}.json")) as f:
        lbl = json.load(f)
    pts_lidar = np.stack([pcd["x"], pcd["y"], pcd["z"]], axis=-1)
    pts_cam = pts_lidar @ T_l2c[:3, :3].T + T_l2c[:3, 3][None, :]

    for obj in lbl["pcd"]["objs"]:
        oid = obj["id"]
        cond = obj["condition"]
        cond_counts[cond] = cond_counts.get(cond, 0) + 1
        valid_counts[obj["valid"]] += 1

        n_l = np.array(obj["plane_normal"], dtype=np.float64)
        pc_l = np.array(obj["depth_point"], dtype=np.float64)
        assert n_l[2] < 0, f"{stem} obj {oid} nz={n_l[2]}"
        n_c, pc_c = transform_plane(n_l, pc_l, T_l2c)
        u_c, v_c = obj["anchor_2d"]
        r_c = pinhole_ray(u_c, v_c, K)
        pc_rec = obj["depth_cam_gt"] * r_c
        max_pc_err = max(max_pc_err, float(np.linalg.norm(pc_rec - pc_c)))

        if obj["valid"] == 1:
            m_pts = (pcd["point_instance_id"] == oid)
            m1 = m_pts & (pcd["point_label"] == 1)
            m0 = m_pts & (pcd["point_label"] == 0)
            if np.any(m1):
                res1 = np.abs((pts_cam[m1] - pc_c[None, :]) @ n_c)
                body_res_list.append(float(np.mean(res1)))
            if np.any(m0) and cond == "protruding_bag":
                res0 = (pts_cam[m0] - pc_c[None, :]) @ n_c
                bulge_res_list.append(float(np.mean(res0)))

print(f"Verified 450 frames | max |Pc_cam - Zc*rc| = {max_pc_err:.2e} m")
print(f"valid counts: {valid_counts} | conditions: {cond_counts}")
print(f"mean body point residual: {np.mean(body_res_list)*1000:.2f} mm (max={np.max(body_res_list)*1000:.2f} mm)")
print(f"mean bulge signed protrusion: {np.mean(bulge_res_list)*1000:.2f} mm (min={np.min(bulge_res_list)*1000:.2f} mm)")
assert max_pc_err < 1e-4

sample_stems = [splits["train"][0], splits["train"][5], splits["val"][0], splits["test"][5]]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for col, stem in enumerate(sample_stems):
    img = cv2.imread(os.path.join(DATA_DIR, "images", f"{stem}.png"))[:, :, ::-1]
    pcd = read_v13_pcd(os.path.join(DATA_DIR, "pcd", f"{stem}.pcd"))
    with open(os.path.join(DATA_DIR, "labels", f"{stem}.json")) as f:
        lbl = json.load(f)

    axes[0, col].imshow(img)
    for o in lbl["pcd"]["objs"]:
        u, v = o["anchor_2d"]
        c_mk = "r" if o["condition"] == "protruding_bag" else ("y" if o["valid"] == 0 else "lime")
        axes[0, col].scatter([u], [v], c=c_mk, s=36, edgecolors="k")
        axes[0, col].text(u + 4, v - 4, f"{o['id']}:{o['condition'][:4]}", color="white", fontsize=7,
                          bbox=dict(facecolor="black", alpha=0.5, pad=1))
    axes[0, col].set_title(f"{stem} ({'sparse' if lbl['is_sparse_scene'] else 'dense'})", fontsize=9)
    axes[0, col].axis("off")

    pts_lidar = np.stack([pcd["x"], pcd["y"], pcd["z"]], axis=-1)
    pts_cam = pts_lidar @ T_l2c[:3, :3].T + T_l2c[:3, 3][None, :]
    z = pts_cam[:, 2]
    vz = z > 0.2
    up = K[0, 0] * pts_cam[vz, 0] / z[vz] + K[0, 2]
    vp = K[1, 1] * pts_cam[vz, 1] / z[vz] + K[1, 2]
    in_b = (up >= 0) & (up < 640) & (vp >= 0) & (vp < 360)
    pl = pcd["point_label"][vz][in_b]
    up, vp = up[in_b], vp[in_b]

    axes[1, col].imshow(img * 0.45 / 255.0)
    for val, c_pt, s_pt in [(-1, "gray", 1.5), (1, "deepskyblue", 3.5), (0, "red", 5.5)]:
        m = pl == val
        if np.any(m):
            axes[1, col].scatter(up[m], vp[m], c=c_pt, s=s_pt)
    axes[1, col].set_title("LiDAR point_label (-1/1/0)", fontsize=9)
    axes[1, col].axis("off")

plt.tight_layout()
out_fig = os.path.join(ROOT, "results/plots/dataset_samples.png")
plt.savefig(out_fig, dpi=150)
print("Saved sample check figure:", out_fig)
