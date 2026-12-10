"""Unit tests verifying Plan-2 geometry invariants and real v1.3 PCD parsing."""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.geometry import (
    compute_edt_anchor,
    pinhole_ray,
    frustum_rotation_from_ray,
    reconstruct_anchor_3d,
    normal_orient_toward_cam,
    gram_schmidt_plane_basis,
    transform_plane,
    read_v13_pcd,
    write_v13_pcd,
    V13_PCD_DTYPE,
)


REAL_DELIVERY_DIR = os.path.expanduser(
    "~/Desktop/yunyi/clamp_car/delivery/clamp_agv_old_01_20261122_172448_003"
)


def test_pinhole_ray_unnormalized_and_corners():
    with open(os.path.join(REAL_DELIVERY_DIR, "calib/camera_lidar_calib.json")) as f:
        calib = json.load(f)
    K = np.array(calib["camera"]["cam_K"], dtype=np.float64)
    W, H = calib["camera"]["width"], calib["camera"]["height"]

    for u, v in [(0.0, 0.0), (W - 1.0, H - 1.0), (K[0, 2], K[1, 2]), (320.5, 910.2)]:
        r_c = pinhole_ray(u, v, K)
        assert abs(r_c[2] - 1.0) < 1e-12, f"r_c[2] must be 1.0, got {r_c[2]}"
        z_c = 3.45
        p_c = reconstruct_anchor_3d(z_c, r_c)
        assert abs(p_c[2] - z_c) < 1e-12, f"p_c[2] must equal Z_c={z_c}, got {p_c[2]}"
        # Reproject p_c back to pixel
        uv_reproj = K @ p_c
        u_rec, v_rec = uv_reproj[0] / uv_reproj[2], uv_reproj[1] / uv_reproj[2]
        assert abs(u_rec - u) < 1e-9 and abs(v_rec - v) < 1e-9

    # Verify corner ray norm differs noticeably from 1.0 (catching unitization bug)
    r_corner = pinhole_ray(0.0, 0.0, K)
    assert np.linalg.norm(r_corner) > 1.3, "Corner ray norm should be > 1.3 (otherwise ~46% bias wouldn't exist)"


def test_frustum_rotation_and_roundtrip():
    with open(os.path.join(REAL_DELIVERY_DIR, "calib/camera_lidar_calib.json")) as f:
        calib = json.load(f)
    K = np.array(calib["camera"]["cam_K"], dtype=np.float64)
    T_l2c = np.array(calib["extrinsic"]["T_lidar_to_cam"], dtype=np.float64)
    T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)

    for u, v in [(100.0, 120.0), (915.0, 484.0), (1800.0, 950.0)]:
        r_c = pinhole_ray(u, v, K)
        r_hat = r_c / np.linalg.norm(r_c)
        R_fr = frustum_rotation_from_ray(r_c)

        assert np.allclose(R_fr.T @ R_fr, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R_fr) - 1.0) < 1e-10
        assert np.allclose(R_fr @ r_hat, np.array([0.0, 0.0, 1.0]), atol=1e-10)

        # Round-trip plane lidar -> cam -> frustum -> cam -> lidar
        n_lidar = normal_orient_toward_cam(np.array([0.15, -0.10, -0.98]))
        pc_lidar = np.array([0.4, -0.2, 3.8])
        n_cam, pc_cam = transform_plane(n_lidar, pc_lidar, T_l2c)
        n_fr = R_fr @ n_cam
        pc_fr = R_fr @ pc_cam
        n_cam_rec = R_fr.T @ n_fr
        pc_cam_rec = R_fr.T @ pc_fr
        n_lidar_rec, pc_lidar_rec = transform_plane(n_cam_rec, pc_cam_rec, T_c2l)
        assert np.linalg.norm(n_lidar_rec - n_lidar) < 1e-6
        assert np.linalg.norm(pc_lidar_rec - pc_lidar) < 1e-6


def test_edt_anchor():
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[20:80, 30:90] = 1
    u_c, v_c, edt = compute_edt_anchor(mask)
    assert 55 <= u_c <= 65 and 45 <= v_c <= 55, f"Unexpected center ({u_c}, {v_c})"
    assert abs(edt[int(v_c), int(u_c)] - 30.0) <= 1.5


def test_gram_schmidt_tilted_normals():
    rng = np.random.default_rng(42)
    for _ in range(20):
        yaw = rng.uniform(-0.55, 0.55)
        pitch = rng.uniform(-0.45, 0.45)
        n = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
        n = normal_orient_toward_cam(n)
        ev1, ev2 = gram_schmidt_plane_basis(n)
        assert abs(np.linalg.norm(ev1) - 1.0) < 1e-10
        assert abs(np.linalg.norm(ev2) - 1.0) < 1e-10
        assert abs(np.dot(ev1, n)) < 1e-10
        assert abs(np.dot(ev2, n)) < 1e-10
        assert abs(np.dot(ev1, ev2)) < 1e-10


def test_real_pcd_and_roundtrip(tmp_path="/tmp/test_v13.pcd"):
    pcd_path = os.path.join(REAL_DELIVERY_DIR, "pcd/frame_000001.pcd")
    arr = read_v13_pcd(pcd_path)
    assert len(arr) == 52835, f"Expected 52835 points, got {len(arr)}"
    labels = set(np.unique(arr["point_label"]).tolist())
    assert labels == {-1, 1}, f"Unexpected labels: {labels}"

    write_v13_pcd(tmp_path, arr[:100])
    arr2 = read_v13_pcd(tmp_path)
    assert len(arr2) == 100
    assert np.allclose(arr2["x"], arr[:100]["x"])
    assert np.array_equal(arr2["point_instance_id"], arr[:100]["point_instance_id"])


if __name__ == "__main__":
    test_pinhole_ray_unnormalized_and_corners()
    test_frustum_rotation_and_roundtrip()
    test_edt_anchor()
    test_gram_schmidt_tilted_normals()
    test_real_pcd_and_roundtrip()
    print("ALL GEOMETRY UNIT TESTS PASSED!")
