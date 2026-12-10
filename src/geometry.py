"""Core 3D/2D geometry utilities and v1.3 PCD I/O for Plan-2 instance plane regression."""

from typing import Tuple
import cv2
import numpy as np


V13_PCD_DTYPE = np.dtype([
    ("x", "<f4"),
    ("y", "<f4"),
    ("z", "<f4"),
    ("intensity", "<f4"),
    ("point_label", "<i4"),
    ("point_instance_id", "<i4"),
])


def compute_edt_anchor(mask_bool: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Compute exact Euclidean distance transform (EDT) and deterministic argmax anchor pixel (u_c, v_c).

    Uses a 1-px zero border matching OpenCV's mask erosion convention so boundary pixels have EDT = 1.
    Returns (u_c, v_c, edt_map) where u_c is column (x) and v_c is row (y).
    """
    mask_u8 = (mask_bool.astype(np.uint8) > 0).astype(np.uint8) * 255
    h, w = mask_u8.shape
    if not np.any(mask_u8):
        return float(w) * 0.5, float(h) * 0.5, np.zeros((h, w), dtype=np.float32)

    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist_padded = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    edt = dist_padded[1:-1, 1:-1].astype(np.float32)

    # Deterministic tie-breaking: row-major first argmax inside the mask
    flat_idx = int(np.argmax(edt))
    v_c, u_c = divmod(flat_idx, w)
    return float(u_c), float(v_c), edt


def pinhole_ray(u_c: float, v_c: float, K: np.ndarray) -> np.ndarray:
    """Return unnormalized pinhole ray r_c = K^-1 [u_c, v_c, 1]^T with r_c[2] == 1.0 strictly.

    CRITICAL: Do NOT unitize r_c, because P_c = Z_c * r_c assumes z-component equals 1.0
    so Z_c is exact metric depth along the camera optical Z-axis.
    """
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    return np.array([(float(u_c) - cx) / fx, (float(v_c) - cy) / fy, 1.0], dtype=np.float64)


def frustum_rotation_from_ray(r_c: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 rotation R_frustum (det=+1) mapping unit ray r_hat -> [0, 0, 1]^T.

    Here p_frustum = R_frustum @ p_cam, and p_cam = R_frustum.T @ p_frustum.
    """
    r_c = np.asarray(r_c, dtype=np.float64)
    z_axis = r_c / (np.linalg.norm(r_c) + 1e-12)

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, ref))) > 0.95:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x_axis = ref - np.dot(ref, z_axis) * z_axis
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / (np.linalg.norm(y_axis) + 1e-12)

    R = np.stack([x_axis, y_axis, z_axis], axis=0)
    return R


def reconstruct_anchor_3d(z_c: float, r_c: np.ndarray) -> np.ndarray:
    """Reconstruct camera-frame 3D anchor point P_c = Z_c * r_c (using unnormalized r_c)."""
    return float(z_c) * np.asarray(r_c, dtype=np.float64)


def normal_orient_toward_cam(n: np.ndarray) -> np.ndarray:
    """Return unit normal oriented toward camera/lidar (n_z < 0)."""
    n = np.asarray(n, dtype=np.float64)
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    n = n / norm
    if n[2] > 0.0:
        n = -n
    return n


def gram_schmidt_plane_basis(n_base: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Construct orthonormal in-plane basis (ev1, ev2) for arbitrary 3D tilted normal n_base.

    Replaces hardcoded vertical-face (0,0,1) basis so tilted cotton bales have valid orthonormal frames.
    """
    n_unit = np.asarray(n_base, dtype=np.float64)
    n_unit = n_unit / (np.linalg.norm(n_unit) + 1e-12)

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up, n_unit))) > 0.95:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    ev1 = up - np.dot(up, n_unit) * n_unit
    ev1 = ev1 / (np.linalg.norm(ev1) + 1e-12)
    ev2 = np.cross(n_unit, ev1)
    ev2 = ev2 / (np.linalg.norm(ev2) + 1e-12)
    return ev1, ev2


def transform_plane(n: np.ndarray, pc: np.ndarray, T_4x4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rigidly transform plane (normal n, anchor pc) by 4x4 homogeneous transform T_4x4."""
    R = T_4x4[:3, :3]
    t = T_4x4[:3, 3]
    n_dst = R @ np.asarray(n, dtype=np.float64)
    n_dst = n_dst / (np.linalg.norm(n_dst) + 1e-12)
    pc_dst = R @ np.asarray(pc, dtype=np.float64) + t
    return n_dst, pc_dst


def project_points_to_image(
    pts_lidar: np.ndarray, T_lidar_to_cam: np.ndarray, K: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform N x 3 LiDAR points to camera frame and project to image pixels.

    Returns (pts_cam [N,3], u [N], v [N], valid_z [N]).
    """
    R = T_lidar_to_cam[:3, :3]
    t = T_lidar_to_cam[:3, 3]
    pts_cam = pts_lidar @ R.T + t[None, :]
    z = pts_cam[:, 2]
    valid_z = z > 0.01
    z_safe = np.where(valid_z, z, 1.0)
    u = K[0, 0] * (pts_cam[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (pts_cam[:, 1] / z_safe) + K[1, 2]
    return pts_cam, u, v, valid_z


def read_v13_pcd(path: str) -> np.ndarray:
    """Read binary or ASCII v0.7 PCD file with v1.3 fields (x, y, z, intensity, point_label, point_instance_id)."""
    type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 4): "<i4", ("U", 4): "<u4", ("I", 1): "<i1", ("U", 1): "<u1"}
    fields, sizes, types, counts = [], [], [], []
    n_points = 0
    data_mode = "binary"

    with open(path, "rb") as f:
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Malformed PCD header in {path}")
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            if key == "FIELDS":
                fields = parts[1:]
            elif key == "SIZE":
                sizes = [int(x) for x in parts[1:]]
            elif key == "TYPE":
                types = parts[1:]
            elif key == "COUNT":
                counts = [int(x) for x in parts[1:]]
            elif key == "POINTS":
                n_points = int(parts[1])
            elif key == "DATA":
                data_mode = parts[1].lower()
                break

        if not counts:
            counts = [1] * len(fields)
        dtype_list = []
        for fld, sz, tp, cnt in zip(fields, sizes, types, counts):
            dt_str = type_map[(tp.upper(), sz)]
            if cnt == 1:
                dtype_list.append((fld, dt_str))
            else:
                dtype_list.append((fld, dt_str, (cnt,)))
        dt = np.dtype(dtype_list)

        if data_mode == "binary":
            raw = f.read(n_points * dt.itemsize)
            arr = np.frombuffer(raw, dtype=dt).copy()
        elif data_mode == "ascii":
            txt = f.read().decode("ascii")
            rows = [tuple(float(x) if tp == "F" else int(float(x)) for x, tp in zip(ln.split(), types))
                    for ln in txt.splitlines() if ln.strip()]
            arr = np.array(rows, dtype=dt)
        else:
            raise NotImplementedError(f"Unsupported PCD DATA mode: {data_mode}")
    return arr


def write_v13_pcd(path: str, arr: np.ndarray) -> None:
    """Write binary v0.7 PCD file in exact v1.3 schema."""
    arr_out = np.asarray(arr, dtype=V13_PCD_DTYPE)
    n = len(arr_out)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity point_label point_instance_id\n"
        "SIZE 4 4 4 4 4 4\n"
        "TYPE F F F F I I\n"
        "COUNT 1 1 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(arr_out.tobytes())
