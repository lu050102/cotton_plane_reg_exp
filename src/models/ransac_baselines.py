"""Classical geometric RANSAC baselines (Vertical-constrained & full 3D RANSAC)."""

from typing import Tuple
import numpy as np


def _intersect_ray(n: np.ndarray, p0: np.ndarray, r_c: np.ndarray, z_fallback: float) -> Tuple[float, np.ndarray]:
    den = float(np.dot(n, r_c))
    if abs(den) < 0.15:
        z_c = z_fallback
    else:
        z_c = float(np.dot(n, p0) / den)
    if z_c < 0.4 or z_c > 12.0:
        z_c = z_fallback
    return z_c, z_c * r_c


def ransac_3d_plane(
    pts_cam: np.ndarray,
    r_c: np.ndarray,
    n_iters: int = 160,
    tol: float = 0.03,
    seed: int = 42,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Standard 3D RANSAC plane fitting + SVD refit. Returns (n_cam, z_c, p_c, valid_prob)."""
    if len(pts_cam) < 6:
        z_f = float(np.median(pts_cam[:, 2])) if len(pts_cam) > 0 else 3.5
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, z_f, z_f * r_c, 0.0

    z_med = float(np.median(pts_cam[:, 2]))
    rng = np.random.default_rng(seed)
    n_pts = len(pts_cam)
    best_inliers = None
    best_cnt = -1

    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts_cam[idx[0]], pts_cam[idx[1]], pts_cam[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        dist = np.abs((pts_cam - p0[None, :]) @ n)
        cnt = int(np.sum(dist < tol))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = dist < tol

    if best_inliers is None or best_cnt < 4:
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, z_med, z_med * r_c, 0.0

    in_pts = pts_cam[best_inliers]
    mu = in_pts.mean(axis=0)
    cov = np.cov((in_pts - mu).T)
    _, vecs = np.linalg.eigh(cov)
    n_fit = vecs[:, 0]
    if n_fit[2] > 0:
        n_fit = -n_fit

    # Heuristic validity check: inlier ratio & point spread
    inlier_ratio = float(best_cnt) / float(n_pts)
    vals = np.linalg.eigvalsh(cov)
    spread_ok = vals[1] > 0.004  # non-collinear
    valid_prob = float(np.clip(inlier_ratio, 0.0, 1.0)) if (best_cnt >= 6 and spread_ok) else 0.2
    z_c, p_c = _intersect_ray(n_fit, mu, r_c, z_med)
    return n_fit, z_c, p_c, valid_prob


def ransac_vertical_plane(
    pts_cam: np.ndarray,
    r_c: np.ndarray,
    n_iters: int = 160,
    tol: float = 0.03,
    seed: int = 42,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """2D XZ-plane RANSAC assuming strict vertical face (n_y = 0 in camera frame, matching legacy VerticalPlane)."""
    if len(pts_cam) < 6:
        z_f = float(np.median(pts_cam[:, 2])) if len(pts_cam) > 0 else 3.5
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, z_f, z_f * r_c, 0.0

    z_med = float(np.median(pts_cam[:, 2]))
    xz = pts_cam[:, [0, 2]]
    rng = np.random.default_rng(seed)
    n_pts = len(xz)
    best_inliers = None
    best_cnt = -1

    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=2, replace=False)
        p0, p1 = xz[idx[0]], xz[idx[1]]
        d = p1 - p0
        norm = np.linalg.norm(d)
        if norm < 1e-6:
            continue
        n2 = np.array([-d[1], d[0]], dtype=np.float64) / norm
        dist = np.abs((xz - p0[None, :]) @ n2)
        cnt = int(np.sum(dist < tol))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = dist < tol

    if best_inliers is None or best_cnt < 4:
        n_f = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return n_f, z_med, z_med * r_c, 0.0

    in_xz = xz[best_inliers]
    mu_xz = in_xz.mean(axis=0)
    _, _, vh = np.linalg.svd(in_xz - mu_xz, full_matrices=False)
    n2_fit = vh[-1]
    n_fit = np.array([n2_fit[0], 0.0, n2_fit[1]], dtype=np.float64)
    n_fit = n_fit / (np.linalg.norm(n_fit) + 1e-12)
    if n_fit[2] > 0:
        n_fit = -n_fit

    mu_3d = np.array([mu_xz[0], float(pts_cam[best_inliers, 1].mean()), mu_xz[1]], dtype=np.float64)
    inlier_ratio = float(best_cnt) / float(n_pts)
    valid_prob = float(np.clip(inlier_ratio, 0.0, 1.0)) if best_cnt >= 6 else 0.2
    z_c, p_c = _intersect_ray(n_fit, mu_3d, r_c, z_med)
    return n_fit, z_c, p_c, valid_prob
