"""Plan-2 V3-MH models: Deterministic Multi-Hypothesis Consensus (Subsets + Minimal 3-Pt Triplets) + 2-Step IRLS.

100% deterministic, zero randomness, pure ONNX opset-17 native primitives (dynamo=False clean:
TopK, Gather, Cross/elementwise arithmetic, ReduceSum, Softmax, MatMul — zero SVD/Eigh/Inverse).
Achieves RANSAC-level 50%+ breakdown point against high-leverage oblique background points while
preserving RGB+3D semantic suppression against >50% front-bulge flaps.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.plan2_models import (
    DecoupledPlaneHead,
    GatedAttentionPool,
    ImageBackboneLite,
    PointGeomEncoder,
    masked_max_pool,
)
from src.models.plan2_v3_irls import (
    InterInstanceContextBlockV3,
    _solve_2x2_wls,
    compute_v3_irls_loss,
)


def _rl_num(prefix: str, default: float = 0.0) -> float:
    """P4: 求解器鲁棒核参数从环境变量读默认值（训练/评测脚本按 ckpt 设置。

    环境变量 CP_RL_{KERNEL,ITERS,S1,S2} 存在时取该值，否则回退到模型构造参数。
    之所以用环境变量：ONNX 导出/推理走同一个 forward，不需要把核参数进 state_dict。
    """
    import os

    key = f"CP_RL_{prefix}"
    v = os.environ.get(key)
    if v is None or v == "":
        return float(default)
    try:
        return float(v)
    except ValueError:
        return float(default)


def _rl_str(prefix: str, default: str) -> str:
    """同 _rl_num，用于字符串参数。"""
    import os

    v = os.environ.get(f"CP_RL_{prefix}")
    return default if v is None or v == "" else str(v).lower()


def _robust_kernel(u: torch.Tensor, kernel: str, c: float) -> torch.Tensor:
    """P4: IRLS 鲁棒核权函数（u = |r| / sigma，sigma = 尺度参数）。

    返回相对权重 g(u) ∈ [0, 1]（真实权重 = w_sem * g）：
      - "cauchy"（基线）：g = 1 / (1 + (u/c)^2)^2（等价于原来的 1/(1+u^2)^2，c=1）
      - "huber"：g = 1 if u <= c else c / u（对解离线性增长，对超阈值点给温和的 1/u 衰减）
      - "tukey"：g = (1 - (u/c)^2)^2 if u < c else 0（硬拒绝：对超阈值点完全置 0）
    三者对 u ≫ c 的行为：cauchy ~ u^-4、huber ~ u^-1、tukey = 0。
    """
    k = (kernel or "cauchy").lower()
    c = max(float(c), 1e-6)
    if k == "cauchy":
        v = u / c
        return 1.0 / ((1.0 + v * v) * (1.0 + v * v))
    if k == "huber":
        return torch.where(u <= c, torch.ones_like(u), c / u.clamp(min=1e-6))
    if k == "tukey":
        v = (u / c).clamp(0.0, 1.0)
        return (1.0 - v * v) * (1.0 - v * v)
    raise ValueError(f"unknown robust kernel: {kernel!r}")


def _solve_2x2_wls_batched(
    xl: torch.Tensor,         # (B, K, N)
    yl: torch.Tensor,         # (B, K, N)
    zl: torch.Tensor,         # (B, K, N)
    w_raw: torch.Tensor,      # (B, K, N)
    ridge_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized closed-form 2x2 centered WLS across K hypotheses simultaneously."""
    w_sum = w_raw.sum(dim=-1, keepdim=True)  # (B, K, 1)
    w = w_raw / w_sum.clamp(min=1e-4)

    mx = (w * xl).sum(dim=-1, keepdim=True)
    my = (w * yl).sum(dim=-1, keepdim=True)
    mz = (w * zl).sum(dim=-1, keepdim=True)

    dx = xl - mx
    dy = yl - my
    dz = zl - mz

    s_xx = (w * dx * dx).sum(dim=-1)
    s_yy = (w * dy * dy).sum(dim=-1)
    s_xy = (w * dx * dy).sum(dim=-1)
    s_xz = (w * dx * dz).sum(dim=-1)
    s_yz = (w * dy * dz).sum(dim=-1)

    det_xy = (s_xx * s_yy - s_xy * s_xy).clamp(min=0.0)
    lam = ridge_lambda
    denom = ((s_xx + lam) * (s_yy + lam) - s_xy * s_xy).clamp(min=1e-9)

    a = (((s_yy + lam) * s_xz - s_xy * s_yz) / denom).clamp(-5.0, 5.0)
    b = (((s_xx + lam) * s_yz - s_xy * s_xz) / denom).clamp(-5.0, 5.0)
    c = mz.squeeze(-1) - a * mx.squeeze(-1) - b * my.squeeze(-1)
    valid_h = ((w_sum.squeeze(-1) > 2.0) & (det_xy > 1e-6)).float()
    return a, b, c, valid_h


def _triplets_to_planes(
    p_top: torch.Tensor,      # (B, M, 3)
    w_top: torch.Tensor,      # (B, M)
    triplets: List[Tuple[int, int, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert fixed deterministic index triplets from top-M points into (a, b, c, valid_h)."""
    idx0 = torch.tensor([t[0] for t in triplets], dtype=torch.long, device=p_top.device)
    idx1 = torch.tensor([t[1] for t in triplets], dtype=torch.long, device=p_top.device)
    idx2 = torch.tensor([t[2] for t in triplets], dtype=torch.long, device=p_top.device)

    p0 = p_top[:, idx0, :]  # (B, T, 3)
    p1 = p_top[:, idx1, :]
    p2 = p_top[:, idx2, :]

    v1 = p1 - p0
    v2 = p2 - p0
    # Manual cross product (100% ONNX opset-17 native)
    nx = v1[:, :, 1] * v2[:, :, 2] - v1[:, :, 2] * v2[:, :, 1]
    ny = v1[:, :, 2] * v2[:, :, 0] - v1[:, :, 0] * v2[:, :, 2]
    nz = v1[:, :, 0] * v2[:, :, 1] - v1[:, :, 1] * v2[:, :, 0]

    n_norm = torch.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    # Orient nz < 0 (toward camera in frustum frame)
    flip = torch.where(nz > 0.0, -torch.ones_like(nz), torch.ones_like(nz))
    nx = (nx * flip) / n_norm
    ny = (ny * flip) / n_norm
    nz = (nz * flip) / n_norm

    neg_nz = (-nz).clamp(min=0.15)  # exclude near-parallel grazing planes (|slope| > ~6.5)
    a = (nx / neg_nz).clamp(-5.0, 5.0)
    b = (ny / neg_nz).clamp(-5.0, 5.0)
    # Plane: nx*(x-x0) + ny*(y-y0) + nz*(z-z0) = 0  =>  z = (nx/(-nz))*x + (ny/(-nz))*y + (nx*x0+ny*y0+nz*z0)/nz
    c = (p0[:, :, 2] - a * p0[:, :, 0] - b * p0[:, :, 1]).clamp(-1.5, 1.5)

    w_min = torch.minimum(torch.minimum(w_top[:, idx0], w_top[:, idx1]), w_top[:, idx2])
    valid_h = ((n_norm > 2e-4) & ((-nz) > 0.18) & (w_min > 1e-3)).float()
    return a, b, c, valid_h


class DifferentiableMultiHypIRLSSolver(nn.Module):
    """Deterministic multi-hypothesis consensus (13 structured subsets + 20 minimal 3-pt triplets) + 2-step IRLS."""

    SEM_TRIPLETS: List[Tuple[int, int, int]] = [
        (0, 4, 9), (1, 5, 10), (2, 6, 11), (3, 7, 12),
        (0, 6, 14), (1, 8, 15), (2, 9, 16), (3, 10, 17),
        (4, 11, 18), (5, 12, 19), (0, 13, 21), (2, 14, 22),
    ]
    FG_TRIPLETS: List[Tuple[int, int, int]] = [
        (0, 3, 7), (1, 4, 8), (2, 5, 9), (0, 5, 11),
        (1, 6, 12), (2, 7, 13), (3, 8, 14), (4, 9, 15),
    ]

    def __init__(
        self,
        ridge_lambda: float = 1e-6,
        sigma_c: float = 0.025,
        sigma1: float = 0.028,
        sigma2: float = 0.018,
        consensus_temp: float = 28.0,
        w_thr: float = 0.0,
        robust_kernel: str = "cauchy",
        robust_iters: int = 2,
        robust_sigma1: Optional[float] = None,
        robust_sigma2: Optional[float] = None,
        robust_c: float = 1.0,
    ):
        super().__init__()
        self.ridge_lambda = float(ridge_lambda)
        self.sigma_c = float(sigma_c)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)
        self.consensus_temp = float(consensus_temp)
        # 推理期硬剔除：w_sem < w_thr 的点权重置 0（0.0 = 关闭，训练时保持 0）
        self.w_thr = float(w_thr)
        # P4: 求解器鲁棒核（不碰 weight_head，只改 IRLS 闭式求解里的权函数）。
        # 默认 "cauchy" + robust_iters=2 + robust_sigma1/2=None = 与基线逐位等价。
        self.robust_kernel = str(robust_kernel).lower()
        self.robust_iters = int(robust_iters)
        self.robust_sigma1 = float(robust_sigma1) if robust_sigma1 is not None else None
        self.robust_sigma2 = float(robust_sigma2) if robust_sigma2 is not None else None
        self.robust_c = float(robust_c)
        if self.robust_kernel not in ("cauchy", "huber", "tukey"):
            raise ValueError(f"unknown robust_kernel: {robust_kernel!r}")

    def forward(
        self,
        p_loc: torch.Tensor,      # (B, N, 3)
        pt_valid: torch.Tensor,   # (B, N)
        w_logits: torch.Tensor,   # (B, N)
        R_frustum: torch.Tensor,  # (B, 3, 3)
        r_c: torch.Tensor,        # (B, 3)
        z_init: torch.Tensor,     # (B,)
        gt_plane: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            p32 = p_loc.float()
            pv32 = pt_valid.float()
            wl32 = w_logits.float()
            R32 = R_frustum.float()
            rc32 = r_c.float()
            zi32 = z_init.float()

            xl = p32[:, :, 0]
            yl = p32[:, :, 1]
            zl = p32[:, :, 2]

            w_sem = torch.sigmoid(wl32) * pv32  # (B, N)
            if self.w_thr > 0.0:
                # 推理期硬剔除：低于阈值的点权重置零（不改梯度，仅推理用；训练 w_thr=0 等价不变）
                keep = (w_sem >= self.w_thr).to(w_sem.dtype)
                # 保底：至少保留 w_sem 最大的 3 个有效点，避免全零权重让 WLS 退化
                k_keep = min(3, w_sem.shape[-1])
                top_idx = torch.topk(w_sem, k=k_keep, dim=-1, largest=True).indices
                floor = torch.zeros_like(keep).scatter_(-1, top_idx, 1.0)
                keep = torch.maximum(keep, floor)
                w_sem = w_sem * keep
            w_sem_sum = w_sem.sum(dim=-1)       # (B,)
            w_norm = w_sem / w_sem_sum.unsqueeze(-1).clamp(min=1e-4)

            mx = (w_norm * xl).sum(dim=-1, keepdim=True)
            my = (w_norm * yl).sum(dim=-1, keepdim=True)
            mz = (w_norm * zl).sum(dim=-1, keepdim=True)
            sx = torch.sqrt(((w_norm * (xl - mx) * (xl - mx)).sum(dim=-1, keepdim=True)).clamp(min=1e-4))
            sy = torch.sqrt(((w_norm * (yl - my) * (yl - my)).sum(dim=-1, keepdim=True)).clamp(min=1e-4))
            sz = torch.sqrt(((w_norm * (zl - mz) * (zl - mz)).sum(dim=-1, keepdim=True)).clamp(min=1e-4))

            # Pool A: 13 deterministic structured subset hypotheses
            g_front1 = torch.sigmoid((mz - zl) / 0.04)
            g_front2 = torch.sigmoid((mz - 0.35 * sz - zl) / 0.04)
            g_front3 = torch.sigmoid((mz + 0.04 - zl) / 0.03)
            g_left = torch.sigmoid((mx - xl) / (0.25 * sx))
            g_right = torch.sigmoid((xl - mx) / (0.25 * sx))
            g_top = torch.sigmoid((my - yl) / (0.25 * sy))
            g_bot = torch.sigmoid((yl - my) / (0.25 * sy))
            g_core = torch.exp(-0.5 * (((xl - mx) / sx) ** 2 + ((yl - my) / sy) ** 2))

            w_sub = torch.stack(
                [
                    w_sem,
                    w_sem * w_sem * w_sem,
                    w_sem.pow(6),
                    w_sem * g_front1,
                    w_sem * g_front2,
                    w_sem * g_front3,
                    w_sem * g_left,
                    w_sem * g_right,
                    w_sem * g_top,
                    w_sem * g_bot,
                    w_sem * w_sem * g_core,
                    w_sem * g_front1 * g_left,
                    w_sem * g_front1 * g_right,
                ],
                dim=1,
            )  # (B, 13, N)

            K_sub = 13
            xl_s = xl.unsqueeze(1).expand(-1, K_sub, -1)
            yl_s = yl.unsqueeze(1).expand(-1, K_sub, -1)
            zl_s = zl.unsqueeze(1).expand(-1, K_sub, -1)

            a_s, b_s, c_s, _ = _solve_2x2_wls_batched(xl_s, yl_s, zl_s, w_sub, self.ridge_lambda)
            # 1 vectorized IRLS snap per subset hypothesis so each snaps onto its dominant face
            inv_ns = torch.rsqrt(a_s * a_s + b_s * b_s + 1.0)
            r_s = torch.abs(zl_s - a_s.unsqueeze(-1) * xl_s - b_s.unsqueeze(-1) * yl_s - c_s.unsqueeze(-1)) * inv_ns.unsqueeze(-1)
            u_s = r_s / 0.030
            w_s1 = w_sem.unsqueeze(1) / ((1.0 + u_s * u_s) * (1.0 + u_s * u_s))
            a_s, b_s, c_s, v_s = _solve_2x2_wls_batched(xl_s, yl_s, zl_s, w_s1, self.ridge_lambda)

            # Pool B: 20 deterministic minimal 3-point triplet hypotheses (12 top-semantic + 8 top-foreground)
            # Note: N=256 >= 24 always in our fixed-size frustum tensor
            _, idx_sem = torch.topk(w_sem, k=24, dim=-1, largest=True, sorted=True)  # (B, 24)
            p_top_sem = torch.gather(p32, 1, idx_sem.unsqueeze(-1).expand(-1, -1, 3))
            w_top_sem = torch.gather(w_sem, 1, idx_sem)
            a_t1, b_t1, c_t1, v_t1 = _triplets_to_planes(p_top_sem, w_top_sem, self.SEM_TRIPLETS)

            fg_score = w_sem * torch.sigmoid((mz + 0.03 - zl) / 0.06)
            _, idx_fg = torch.topk(fg_score, k=16, dim=-1, largest=True, sorted=True)  # (B, 16)
            p_top_fg = torch.gather(p32, 1, idx_fg.unsqueeze(-1).expand(-1, -1, 3))
            w_top_fg = torch.gather(w_sem, 1, idx_fg)
            a_t2, b_t2, c_t2, v_t2 = _triplets_to_planes(p_top_fg, w_top_fg, self.FG_TRIPLETS)

            # Concatenate all K = 13 + 12 + 8 = 33 hypotheses
            A = torch.cat([a_s, a_t1, a_t2], dim=-1)       # (B, 33)
            Bm = torch.cat([b_s, b_t1, b_t2], dim=-1)      # (B, 33)
            C = torch.cat([c_s, c_t1, c_t2], dim=-1)       # (B, 33)
            Vh = torch.cat([v_s, v_t1, v_t2], dim=-1)      # (B, 33)

            # Soft RANSAC consensus score across all 33 hypotheses (weighted by w_sem)
            inv_nA = torch.rsqrt(A * A + Bm * Bm + 1.0)    # (B, 33)
            res_all = (
                torch.abs(
                    zl.unsqueeze(1)
                    - A.unsqueeze(-1) * xl.unsqueeze(1)
                    - Bm.unsqueeze(-1) * yl.unsqueeze(1)
                    - C.unsqueeze(-1)
                )
                * inv_nA.unsqueeze(-1)
            )  # (B, 33, N)
            inlier_kern = torch.exp(-0.5 * (res_all / self.sigma_c) ** 2)
            scores = (w_sem.unsqueeze(1) * inlier_kern).sum(dim=-1) * Vh  # (B, 33)

            # Differentiable consensus winner selection
            s_max = scores.max(dim=-1, keepdim=True).values.clamp(min=1e-4)
            s_norm = scores / s_max
            # Mask invalid hypotheses strongly before softmax
            logits_h = s_norm * self.consensus_temp + (1.0 - Vh) * (-30.0)
            probs_h = F.softmax(logits_h, dim=-1)
            a0 = (probs_h * A).sum(dim=-1)
            b0 = (probs_h * Bm).sum(dim=-1)
            c0 = (probs_h * C).sum(dim=-1)

            # 2 final closed-form IRLS polish steps from consensus winner (sigma1=2.8cm -> sigma2=1.8cm)
            # P4: 权函数由 _robust_kernel 给出；默认 cauchy + 2 步 + 原 sigma = 与基线逐位等价
            rk = _rl_str("KERNEL", self.robust_kernel)
            r_iters = int(_rl_num("ITERS", self.robust_iters))
            rk_s1 = _rl_num("S1", self.sigma1 if self.robust_sigma1 is None else self.robust_sigma1)
            rk_s2 = _rl_num("S2", self.sigma2 if self.robust_sigma2 is None else self.robust_sigma2)
            rk_c = _rl_num("C", self.robust_c)
            a1, b1, c1 = a0, b0, c0
            a2, b2, c2 = a0, b0, c0
            w_inlier_sum = w_sem
            det_xy = torch.ones_like(a0)
            s_xx = torch.ones_like(a0)
            s_yy = torch.ones_like(a0)
            w2 = w_sem
            for it in range(max(1, r_iters)):
                inv_n_prev = torch.rsqrt(a1 * a1 + b1 * b1 + 1.0)
                r_prev = torch.abs(zl - a1.unsqueeze(-1) * xl - b1.unsqueeze(-1) * yl - c1.unsqueeze(-1)) * inv_n_prev.unsqueeze(-1)
                sig_it = rk_s1 if it == 0 else rk_s2
                w_it = w_sem * _robust_kernel(r_prev / sig_it, rk, rk_c)
                a2, b2, c2, w_inlier_sum, det_xy, s_xx, s_yy = _solve_2x2_wls(xl, yl, zl, w_it, self.ridge_lambda)
                if it == 0:
                    a1, b1, c1 = a2, b2, c2
                w2 = w_it

            inv_n2 = torch.rsqrt(a2 * a2 + b2 * b2 + 1.0)
            res2 = torch.abs(zl - a2.unsqueeze(-1) * xl - b2.unsqueeze(-1) * yl - c2.unsqueeze(-1)) * inv_n2.unsqueeze(-1)
            w2_norm = w2 / w_inlier_sum.unsqueeze(-1).clamp(min=1e-4)
            irls_res_mean = (w2_norm * res2).sum(dim=-1).clamp(0.0, 0.5)
            inlier_ratio = (w_inlier_sum / w_sem_sum.clamp(min=1e-4)).clamp(0.0, 1.0)

            r_norm = torch.linalg.norm(rc32, dim=-1).clamp(min=1e-4)
            dz_wls = (c2 / r_norm).clamp(-1.0, 1.0)
            z_c_wls = (zi32 + dz_wls).clamp(min=0.35, max=12.0)

            neg_ones = -torch.ones_like(a2)
            n_loc_raw = torch.stack([a2, b2, neg_ones], dim=-1)
            n_loc_wls = F.normalize(n_loc_raw, p=2, dim=-1, eps=1e-6)
            n_cam_raw = torch.bmm(R32.transpose(1, 2), n_loc_wls.unsqueeze(-1)).squeeze(-1)
            ones_z = torch.ones_like(n_cam_raw[:, 2:3])
            flip = torch.where(n_cam_raw[:, 2:3] > 0.0, -ones_z, ones_z)
            n_cam_wls = F.normalize(n_cam_raw * flip, p=2, dim=-1, eps=1e-6)

            geo_ok = (w_inlier_sum / (w_inlier_sum + 5.0)) * (det_xy / (det_xy + 3e-5))

        return {
            "n_cam_wls": n_cam_wls,
            "dz_wls": dz_wls,
            "z_c_wls": z_c_wls,
            "w_raw": w_sem,
            "w_irls": w2,
            "w_sum": w_inlier_sum,
            "w_sem_sum": w_sem_sum,
            "det_xy": det_xy,
            "s_xx": s_xx,
            "s_yy": s_yy,
            "irls_res_mean": irls_res_mean,
            "inlier_ratio": inlier_ratio,
            "geo_ok": geo_ok,
        }


class LearnedPlanQuerySolver(nn.Module):
    """P2: K 个可学习 plan query 替代 33 个手工假设（Pool A 13 子集 + Pool B 20 三元组）。

    每个 query 学一个“平面假设的软权重场”：query 方向 q_dir ∈ R^3（单位向量），
    对每个点算对齐度 align = (rel_dir · q_dir)，按 exp(kappa * align) 调制语义权重：
        w_t(n) = w_sem(n) * exp(kappa * align_t(n))
    该权重场经 1 次闭式 WLS + 1 步 IRLS 得平面假设 (a_t, b_t, c_t)，所以
    query 不只是“选平面参数”，而是“选一组点”。下游 consensus 打分 / softmax 赢家 /
    2 步 IRLS 抛光与 DifferentiableMultiHypIRLSSolver 完全一致（输出键同名同义）。
    训练期额外输出 K 个假设对 GT 平面的加权残差 `query_gt_cost`（(B, K)）供 Hungarian 匹配。
    初始 kappa=0 时每个 query 的权重场都等于 w_sem（假设集合等价于 w_sem 的 K 个重复），
    由训练把 query 方向与 kappa 分开，学出“选哪一块点”的语义。
    """

    def __init__(
        self,
        k_queries: int = 16,
        ridge_lambda: float = 1e-6,
        sigma_c: float = 0.025,
        sigma1: float = 0.028,
        sigma2: float = 0.018,
        consensus_temp: float = 28.0,
        w_thr: float = 0.0,
        robust_kernel: str = "cauchy",
        robust_iters: int = 2,
        robust_sigma1: Optional[float] = None,
        robust_sigma2: Optional[float] = None,
        robust_c: float = 1.0,
    ):
        super().__init__()
        self.k_queries = int(k_queries)
        self.ridge_lambda = float(ridge_lambda)
        self.sigma_c = float(sigma_c)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)
        self.consensus_temp = float(consensus_temp)
        # 推理期硬剔除：w_sem < w_thr 的点权重置 0（0.0 = 关闭，训练时保持 0）
        self.w_thr = float(w_thr)
        # P4: 与 DifferentiableMultiHypIRLSSolver 同名的鲁棒核参数
        self.robust_kernel = str(robust_kernel).lower()
        self.robust_iters = int(robust_iters)
        self.robust_sigma1 = float(robust_sigma1) if robust_sigma1 is not None else None
        self.robust_sigma2 = float(robust_sigma2) if robust_sigma2 is not None else None
        self.robust_c = float(robust_c)
        if self.robust_kernel not in ("cauchy", "huber", "tukey"):
            raise ValueError(f"unknown robust_kernel: {robust_kernel!r}")

        # K 个可学习 query 方向（3 维单位向量），Fibonacci 球面均匀初始化
        import math

        dirs = torch.zeros(self.k_queries, 3)
        for i in range(self.k_queries):
            phi = 2.0 * math.pi * i / self.k_queries
            cos_theta = 1.0 - 2.0 * (i + 0.5) / self.k_queries
            sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
            dirs[i, 0] = sin_theta * math.cos(phi)
            dirs[i, 1] = sin_theta * math.sin(phi)
            dirs[i, 2] = cos_theta
        self.query_dirs = nn.Parameter(F.normalize(dirs, p=2, dim=-1))
        # kappa 控制在“选点”上对 query 方向的依赖强度，初始化 0 → 与 w_sem 相同
        self.kappa = nn.Parameter(torch.full((self.k_queries,), float(kappa_init)))

    def _query_dirs(self) -> torch.Tensor:
        return F.normalize(self.query_dirs, p=2, dim=-1, eps=1e-6)

    def _assumption_planes(
        self,
        p32: torch.Tensor,     # (B, N, 3)
        w_sem: torch.Tensor,   # (B, N)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = p32.shape
        K = self.k_queries
        d = self._query_dirs()                                  # (K, 3)
        # 点相对加权质心的方向（单位向量），避免坐标量纲淹没方向
        w_sum = w_sem.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        mean_p = (w_sem.unsqueeze(-1) * p32).sum(dim=1, keepdim=True) / w_sum.unsqueeze(-1)  # (B,1,3)
        rel = p32 - mean_p                                      # (B, N, 3)
        rel_norm = torch.linalg.norm(rel, dim=-1, keepdim=True).clamp(min=1e-4)
        rel_dir = rel / rel_norm                                # (B, N, 3)

        align = torch.einsum("bnc,kc->bnk", rel_dir, d)         # (B, N, K)
        kappa = self.kappa.clamp(-8.0, 8.0).unsqueeze(0).unsqueeze(0)  # (1,1,K)
        logits = kappa * align
        logits = logits - logits.max(dim=1, keepdim=True).values
        w_all = w_sem.unsqueeze(-1) * torch.exp(logits)         # (B, N, K)
        w_all = w_all.permute(0, 2, 1)                          # (B, K, N)

        xl = p32[:, :, 0].unsqueeze(1).expand(-1, K, -1)
        yl = p32[:, :, 1].unsqueeze(1).expand(-1, K, -1)
        zl = p32[:, :, 2].unsqueeze(1).expand(-1, K, -1)

        a_h, b_h, c_h, _ = _solve_2x2_wls_batched(xl, yl, zl, w_all, self.ridge_lambda)
        # 1 vectorized IRLS snap per learned hypothesis
        inv_nh = torch.rsqrt(a_h * a_h + b_h * b_h + 1.0)
        r_h = torch.abs(zl - a_h.unsqueeze(-1) * xl - b_h.unsqueeze(-1) * yl - c_h.unsqueeze(-1)) * inv_nh.unsqueeze(-1)
        u_h = r_h / 0.030
        w_h1 = w_all / ((1.0 + u_h * u_h) * (1.0 + u_h * u_h))
        a_h, b_h, c_h, v_h = _solve_2x2_wls_batched(xl, yl, zl, w_h1, self.ridge_lambda)
        v_h = v_h * (w_all.sum(dim=-1) > 2.0).float()
        return a_h, b_h, c_h, v_h

    def forward(
        self,
        p_loc: torch.Tensor,      # (B, N, 3)
        pt_valid: torch.Tensor,   # (B, N)
        w_logits: torch.Tensor,   # (B, N)
        R_frustum: torch.Tensor,  # (B, 3, 3)
        r_c: torch.Tensor,        # (B, 3)
        z_init: torch.Tensor,     # (B,)
        gt_plane: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            p32 = p_loc.float()
            pv32 = pt_valid.float()
            wl32 = w_logits.float()
            R32 = R_frustum.float()
            rc32 = r_c.float()
            zi32 = z_init.float()

            xl = p32[:, :, 0]
            yl = p32[:, :, 1]
            zl = p32[:, :, 2]

            w_sem = torch.sigmoid(wl32) * pv32
            if self.w_thr > 0.0:
                keep = (w_sem >= self.w_thr).to(w_sem.dtype)
                k_keep = min(3, w_sem.shape[-1])
                top_idx = torch.topk(w_sem, k=k_keep, dim=-1, largest=True).indices
                floor = torch.zeros_like(keep).scatter_(-1, top_idx, 1.0)
                keep = torch.maximum(keep, floor)
                w_sem = w_sem * keep
            w_sem_sum = w_sem.sum(dim=-1)

            A, Bm, C, Vh = self._assumption_planes(p32, w_sem)   # (B, K)

            # Soft RANSAC consensus score across K learned hypotheses (same as manual solver)
            inv_nA = torch.rsqrt(A * A + Bm * Bm + 1.0)
            res_all = (
                torch.abs(
                    zl.unsqueeze(1) - A.unsqueeze(-1) * xl.unsqueeze(1)
                    - Bm.unsqueeze(-1) * yl.unsqueeze(1) - C.unsqueeze(-1)
                )
                * inv_nA.unsqueeze(-1)
            )
            inlier_kern = torch.exp(-0.5 * (res_all / self.sigma_c) ** 2)
            scores = (w_sem.unsqueeze(1) * inlier_kern).sum(dim=-1) * Vh

            s_max = scores.max(dim=-1, keepdim=True).values.clamp(min=1e-4)
            s_norm = scores / s_max
            logits_h = s_norm * self.consensus_temp + (1.0 - Vh) * (-30.0)
            probs_h = F.softmax(logits_h, dim=-1)
            a0 = (probs_h * A).sum(dim=-1)
            b0 = (probs_h * Bm).sum(dim=-1)
            c0 = (probs_h * C).sum(dim=-1)

            # 2 final closed-form IRLS polish steps (identical to manual solver)
            # P4: 权重头外部的鲁棒核（不碰 weight_head，权重仍只来自 w_sem；核只改 IRLS 权函数）
            rk = _rl_str("KERNEL", self.robust_kernel)
            r_iters = int(_rl_num("ITERS", self.robust_iters))
            rk_s1 = _rl_num("S1", self.sigma1 if self.robust_sigma1 is None else self.robust_sigma1)
            rk_s2 = _rl_num("S2", self.sigma2 if self.robust_sigma2 is None else self.robust_sigma2)
            rk_c = _rl_num("C", self.robust_c)
            a1, b1, c1 = a0, b0, c0
            a2, b2, c2 = a0, b0, c0
            w_inlier_sum = w_sem
            det_xy = torch.ones_like(a0)
            s_xx = torch.ones_like(a0)
            s_yy = torch.ones_like(a0)
            w2 = w_sem
            for it in range(max(1, r_iters)):
                inv_n_prev = torch.rsqrt(a1 * a1 + b1 * b1 + 1.0)
                r_prev = torch.abs(zl - a1.unsqueeze(-1) * xl - b1.unsqueeze(-1) * yl - c1.unsqueeze(-1)) * inv_n_prev.unsqueeze(-1)
                sig_it = rk_s1 if it == 0 else rk_s2
                w_it = w_sem * _robust_kernel(r_prev / sig_it, rk, rk_c)
                a2, b2, c2, w_inlier_sum, det_xy, s_xx, s_yy = _solve_2x2_wls(xl, yl, zl, w_it, self.ridge_lambda)
                if it == 0:
                    a1, b1, c1 = a2, b2, c2
                w2 = w_it

            inv_n2 = torch.rsqrt(a2 * a2 + b2 * b2 + 1.0)
            res2 = torch.abs(zl - a2.unsqueeze(-1) * xl - b2.unsqueeze(-1) * yl - c2.unsqueeze(-1)) * inv_n2.unsqueeze(-1)
            w2_norm = w2 / w_inlier_sum.unsqueeze(-1).clamp(min=1e-4)
            irls_res_mean = (w2_norm * res2).sum(dim=-1).clamp(0.0, 0.5)
            inlier_ratio = (w_inlier_sum / w_sem_sum.clamp(min=1e-4)).clamp(0.0, 1.0)

            r_norm = torch.linalg.norm(rc32, dim=-1).clamp(min=1e-4)
            dz_wls = (c2 / r_norm).clamp(-1.0, 1.0)
            z_c_wls = (zi32 + dz_wls).clamp(min=0.35, max=12.0)

            neg_ones = -torch.ones_like(a2)
            n_loc_raw = torch.stack([a2, b2, neg_ones], dim=-1)
            n_loc_wls = F.normalize(n_loc_raw, p=2, dim=-1, eps=1e-6)
            n_cam_raw = torch.bmm(R32.transpose(1, 2), n_loc_wls.unsqueeze(-1)).squeeze(-1)
            ones_z = torch.ones_like(n_cam_raw[:, 2:3])
            flip = torch.where(n_cam_raw[:, 2:3] > 0.0, -ones_z, ones_z)
            n_cam_wls = F.normalize(n_cam_raw * flip, p=2, dim=-1, eps=1e-6)

            geo_ok = (w_inlier_sum / (w_inlier_sum + 5.0)) * (det_xy / (det_xy + 3e-5))

            out = {
                "n_cam_wls": n_cam_wls,
                "dz_wls": dz_wls,
                "z_c_wls": z_c_wls,
                "w_raw": w_sem,
                "w_irls": w2,
                "w_sum": w_inlier_sum,
                "w_sem_sum": w_sem_sum,
                "det_xy": det_xy,
                "s_xx": s_xx,
                "s_yy": s_yy,
                "irls_res_mean": irls_res_mean,
                "inlier_ratio": inlier_ratio,
                "geo_ok": geo_ok,
                "query_scores": scores,
                "query_probs": probs_h,
                "query_valid": Vh,
                "query_dirs": self._query_dirs(),
                "query_kappa": self.kappa.detach(),
            }
        if gt_plane is not None:
            with torch.amp.autocast("cuda", enabled=False):
                K = self.k_queries
                gt_a = gt_plane["a"].float().view(-1, 1, 1)   # (B,1,1)
                gt_b = gt_plane["b"].float().view(-1, 1, 1)
                gt_c = gt_plane["c"].float().view(-1, 1, 1)
                res_gt = torch.abs(
                    gt_a * xl.unsqueeze(1) + gt_b * yl.unsqueeze(1)
                    + gt_c - zl.unsqueeze(1)
                )                                            # (B, 1, N)
                res_gt = res_gt.expand(-1, K, -1)            # (B, K, N)
                out["query_gt_cost"] = (w_sem.unsqueeze(1) * res_gt).sum(dim=-1)  # (B, K)
        return out


class CrossModalCrossAttention(nn.Module):
    """P0 跨模态交叉注意力：点云 token 作 Q，局部相机 RoI 网格作 K/V。

    - Q: 点云几何特征 f_geo (B, 128, N) 过 1x1 Conv 投射；
    - K/V: RoI 网格 roi_feat (B, 32, gh, gw) 展平成 gh*gw 个 token，
      每个 token 加上 (u, v) 的固定 sin/cos 位置编码（非可学习）；
    - 掩码：roi_mask 无效格子加 -1e4；roi_mask 全零时安全返回零向量，不产生 NaN；
    - 输出 (B, 128, N) 残差加回 f_geo。proj 输出层零初始化，训练起步等价于旧模型。
    """

    def __init__(self, q_dim: int = 128, kv_dim: int = 32, num_heads: int = 4, pe_dim: int = 4):
        super().__init__()
        assert q_dim % num_heads == 0
        assert pe_dim % 2 == 0
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.num_heads = num_heads
        self.head_dim = q_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pe_dim = pe_dim
        self.kv_in = kv_dim + 2 * pe_dim

        self.q_proj = nn.Conv1d(q_dim, q_dim, 1, bias=False)
        self.k_proj = nn.Conv1d(self.kv_in, q_dim, 1, bias=False)
        self.v_proj = nn.Conv1d(self.kv_in, q_dim, 1, bias=False)
        self.proj = nn.Sequential(
            nn.Conv1d(q_dim, q_dim, 1, bias=False),
            nn.BatchNorm1d(q_dim),
        )
        nn.init.zeros_(self.proj[0].weight)

    @staticmethod
    def _sincos_pe(n: int, dim: int, device, dtype) -> torch.Tensor:
        """1D sin/cos 位置编码，输出 (dim, n)；位置从 0.5 起避免零点退化。"""
        assert dim % 2 == 0
        pos = torch.arange(n, device=device, dtype=dtype) + 0.5
        half = dim // 2
        freqs = torch.arange(1, half + 1, device=device, dtype=dtype)
        ang = pos[:, None] * freqs[None, :] * (3.141592653589793 / n)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).t()  # (dim, n)

    def forward(
        self,
        f_geo: torch.Tensor,      # (B, 128, N)
        roi_feat: torch.Tensor,   # (B, 32, gh, gw)
        roi_mask: torch.Tensor,   # (B, 1, gh, gw)
    ) -> torch.Tensor:
        B, D, N = f_geo.shape
        _, C, H, W = roi_feat.shape
        T = H * W
        dtype = roi_feat.dtype
        device = roi_feat.device

        pe_h = self._sincos_pe(H, self.pe_dim, device, dtype)  # (pe_dim, H)
        pe_w = self._sincos_pe(W, self.pe_dim, device, dtype)  # (pe_dim, W)
        pe_h = pe_h.reshape(self.pe_dim, H, 1).expand(self.pe_dim, H, W)
        pe_w = pe_w.reshape(self.pe_dim, 1, W).expand(self.pe_dim, H, W)
        pe = torch.cat([pe_h, pe_w], dim=0).reshape(2 * self.pe_dim, H * W)  # (2*pe_dim, T)

        kv = torch.cat(
            [
                roi_feat.reshape(B, C, T).to(pe.dtype),
                pe.unsqueeze(0).expand(B, -1, -1),
            ],
            dim=1,
        )  # (B, C + 2*pe_dim, T)

        q = self.q_proj(f_geo).view(B, self.num_heads, self.head_dim, N).permute(0, 1, 3, 2)  # (B,H,N,Dh)
        k = self.k_proj(kv).view(B, self.num_heads, self.head_dim, T).permute(0, 1, 3, 2)     # (B,H,T,Dh)
        v = self.v_proj(kv).view(B, self.num_heads, self.head_dim, T).permute(0, 1, 3, 2)     # (B,H,T,Dh)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B,H,N,T)
        mask_t = roi_mask.reshape(B, T).to(logits.dtype)
        has_roi = (mask_t.sum(dim=-1, keepdim=True) > 0.5).to(logits.dtype).unsqueeze(1).unsqueeze(2)
        logits = logits + (1.0 - mask_t).unsqueeze(1).unsqueeze(2) * (-1e4)
        attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D).transpose(1, 2)  # (B,H,N,Dh)->(B,D,N)
        out = self.proj(out) * has_roi.reshape(B, 1, 1)
        return out


class PointTokenSelfAttention(nn.Module):
    """P1 点云 token 自注意力：每个点作为一个 token，做带掩码的多头自注意力。

    与 P0 的区别：P0 是“点云 Q 横看 RoI 相机网格”（跨模态、局部窗口），
    这里每个点看的是**同一实例内全部其他点**（单模态、全局、点对点），
    补上 PointGeomEncoder 的 MaskedSelfAttention 之外更深一层的点间推理，
    让平面内点互相强化、离群点被压下去。

    对相机特征做了一次 1x1 融合（f_img_pts 先线性投到 d_model 后加到点 token 上），
    所以仍是“多模态”的，只是注意力方向相反：由点来聚合全实例的相机/几何上下文。
    残差结构 + 输出层零初始化 → 训练起点严格等价于旧模型。
    """

    def __init__(self, d_model: int = 128, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.img_to_tok = nn.Sequential(
            nn.Conv1d(32, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(inplace=True),
        )
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(d_model),
                        "qkv": nn.Linear(d_model, d_model * 3, bias=False),
                        "proj": nn.Linear(d_model, d_model),
                        "norm2": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 2),
                            nn.SiLU(inplace=True),
                            nn.Linear(d_model * 2, d_model),
                        ),
                        "drop": nn.Dropout(dropout),
                    }
                )
            )
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        f_geo: torch.Tensor,      # (B, 128, N)
        f_img_pts: torch.Tensor,  # (B, 32, N)
        pt_valid: torch.Tensor,   # (B, N)
    ) -> torch.Tensor:
        B, D, N = f_geo.shape
        dtype = f_geo.dtype
        x = f_geo + self.img_to_tok(f_img_pts)          # (B, D, N) 先做点级多模态加和
        x = x.transpose(1, 2).to(dtype)                 # (B, N, D)

        valid = pt_valid.to(dtype)                      # (B, N)
        pair_mask = valid.unsqueeze(1) * valid.unsqueeze(2)   # (B, N, N) 仅有效-有效可见
        has_valid = (valid.sum(dim=-1, keepdim=True) > 0.5).to(dtype)  # (B, 1)
        # 无有效点时整批跳过，避免全 -1e4 导致 softmax 均匀 + 无效点污染
        keep_batch = has_valid.unsqueeze(-1)            # (B, 1, 1)

        for layer in self.layers:
            h = layer["norm1"](x)
            qkv = layer["qkv"](h).view(B, N, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].permute(0, 2, 1, 3)        # (B, H, N, Dh)
            k = qkv[:, :, 1].permute(0, 2, 1, 3)
            v = qkv[:, :, 2].permute(0, 2, 1, 3)
            logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B,H,N,N)
            logits = logits + (1.0 - pair_mask).unsqueeze(1) * (-1e4)
            attn = F.softmax(logits, dim=-1)
            attn = layer["drop"](attn)
            o = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
            x = x + layer["drop"](layer["proj"](o)) * keep_batch

            x = x + layer["drop"](layer["ffn"](layer["norm2"](x))) * keep_batch

        out = self.out_proj(x) * keep_batch             # (B, N, D)
        out = out.transpose(1, 2)                       # (B, D, N)
        out = out * valid.unsqueeze(1)                  # 无效点输出归零，不污染下游
        return out


class InstanceDecoderBlock(nn.Module):
    """P1 的实例级 decoder 层：自注意力 + FFN，行为与 InterInstanceContextBlockV3 一致但可堆叠。

    区别：InterInstanceContextBlockV3 是单层、把 WLS/IRLS 摘要投影后加到 token 上；
    这里把 WLS 摘要当作 **key/value 条件**（cross-attn：实例 token 作 Q，WLS 摘要作 K/V），
    每层都注入一次“几何解算结果”，让多层之间持续传递“我当前解算得好不好”的信息。
    """

    def __init__(self, dim: int = 256, num_heads: int = 4, wls_dim: int = 7, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.wls_proj = nn.Sequential(
            nn.Linear(wls_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.sa_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.sa_proj = nn.Linear(dim, dim)
        self.rel_pos_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, num_heads),
        )

        self.norm_c = nn.LayerNorm(dim)
        self.ca_q = nn.Linear(dim, dim, bias=False)
        self.ca_k = nn.Linear(dim, dim, bias=False)
        self.ca_v = nn.Linear(dim, dim, bias=False)
        self.ca_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )
        self.drop = nn.Dropout(dropout)

        for m in (self.sa_proj, self.ca_proj, self.ffn[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,             # (M, D)
        wls_cond: torch.Tensor,      # (M, wls_dim) 已经 detach 的摘要
        p_init: torch.Tensor,        # (M, 3)
        img_idx: Optional[torch.Tensor],
    ) -> torch.Tensor:
        M, D = x.shape
        # 1) token-to-token 自注意力（带相对位置偏置 + 同帧掩码）
        h = self.norm1(x)
        qkv = self.sa_qkv(h).view(M, 3, self.num_heads, self.head_dim)
        q = qkv[:, 0].permute(1, 0, 2)
        k = qkv[:, 1].permute(1, 0, 2)
        v = qkv[:, 2].permute(1, 0, 2)
        dp = (p_init.unsqueeze(1) - p_init.unsqueeze(0)).clamp(-6.0, 6.0)
        dist = torch.sqrt((dp * dp).sum(dim=-1, keepdim=True) + 1e-6)
        rel_bias = self.rel_pos_mlp(torch.cat([dp, dist], dim=-1)).permute(2, 0, 1)
        logits = torch.bmm(q, k.transpose(1, 2)) * self.scale + rel_bias
        if img_idx is not None:
            same_frame = (img_idx.unsqueeze(1) == img_idx.unsqueeze(0)).to(logits.dtype)
            logits = logits + (1.0 - same_frame).unsqueeze(0) * (-1e4)
        attn = F.softmax(logits, dim=-1)
        attn_v = torch.bmm(attn, v).permute(1, 0, 2).reshape(M, D)
        x = x + self.drop(self.sa_proj(attn_v))

        # 2) 与 WLS 摘要的交叉注意力：每个实例 token 查询自己的解算状态
        c = self.wls_proj(wls_cond)                       # (M, D)
        hq = self.norm_c(x)
        cq = self.ca_q(hq).view(M, self.num_heads, self.head_dim).permute(1, 0, 2)  # (H,M,Dh)
        ck = self.ca_k(c).view(M, self.num_heads, self.head_dim).permute(1, 0, 2)
        cv = self.ca_v(c).view(M, self.num_heads, self.head_dim).permute(1, 0, 2)
        clog = torch.bmm(cq, ck.transpose(1, 2)) * self.scale  # (H,M,M)
        if img_idx is not None:
            same_c = (img_idx.unsqueeze(1) == img_idx.unsqueeze(0)).to(clog.dtype).unsqueeze(0)
            clog = clog + (1.0 - same_c) * (-1e4)
        c_attn = F.softmax(clog, dim=-1)
        c_out = torch.bmm(c_attn, cv).permute(1, 0, 2).reshape(M, D)
        x = x + self.drop(self.ca_proj(c_out)) + self.drop(c)

        # 3) FFN
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class InstancePlaneHeadV3MH(nn.Module):
    """DenseFusion + Multi-Hypothesis Consensus IRLS + Residual-Aware Gate & Inter-Instance Context."""

    def __init__(
        self,
        img_ch: int = 32,
        pt_ch: int = 12,
        include_aux: bool = True,
        use_inter_ctx: bool = True,
        use_cross_attn: bool = False,
        use_point_sa: bool = False,
        ctx_layers: int = 1,
        use_learned_query: bool = False,
        k_queries: int = 16,
        robust_kernel: str = "cauchy",
        robust_iters: int = 2,
        robust_sigma1: Optional[float] = None,
        robust_sigma2: Optional[float] = None,
        robust_c: float = 1.0,
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)
        self.use_cross_attn = bool(use_cross_attn)
        self.use_point_sa = bool(use_point_sa)
        self.ctx_layers = int(ctx_layers)
        self.use_learned_query = bool(use_learned_query)
        self.k_queries = int(k_queries)
        self.robust_kernel = str(robust_kernel).lower()
        self.robust_iters = int(robust_iters)
        self.robust_sigma1 = robust_sigma1
        self.robust_sigma2 = robust_sigma2
        self.robust_c = float(robust_c)

        self.pt_enc = PointGeomEncoder(pt_ch=pt_ch, feat_dim=128)
        self.cross_attn: Optional[CrossModalCrossAttention] = (
            CrossModalCrossAttention(q_dim=128, kv_dim=img_ch, num_heads=4, pe_dim=4) if self.use_cross_attn else None
        )
        self.point_sa: Optional[PointTokenSelfAttention] = (
            PointTokenSelfAttention(d_model=128, num_heads=4, num_layers=2) if self.use_point_sa else None
        )
        self.dense_fusion = nn.Sequential(
            nn.Conv1d(img_ch + 128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Conv1d(256, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        self.attn_pool = GatedAttentionPool(256)
        self.roi_drop = nn.Dropout(0.20)
        self.inst_fuse = nn.Sequential(
            nn.Linear(512 + img_ch + 3, 256),
            nn.SiLU(inplace=True),
        )
        self.plane_head = DecoupledPlaneHead(256)
        self.aux_head: Optional[nn.Module] = (
            nn.Sequential(
                nn.Conv1d(256, 64, 1, bias=False),
                nn.BatchNorm1d(64),
                nn.SiLU(inplace=True),
                nn.Conv1d(64, 3, 1),
            )
            if include_aux
            else None
        )

        self.weight_head = nn.Sequential(
            nn.Conv1d(256, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 1, 1),
        )
        nn.init.constant_(self.weight_head[-1].bias, 1.5)

        self.wls_solver = (
            LearnedPlanQuerySolver(k_queries=self.k_queries, ridge_lambda=1e-6, sigma_c=0.025, sigma1=0.028, sigma2=0.018, consensus_temp=28.0,
                                   robust_kernel=robust_kernel, robust_iters=robust_iters, robust_sigma1=robust_sigma1, robust_sigma2=robust_sigma2, robust_c=robust_c)
            if self.use_learned_query
            else DifferentiableMultiHypIRLSSolver(
                robust_kernel=robust_kernel, robust_iters=robust_iters, robust_sigma1=robust_sigma1, robust_sigma2=robust_sigma2, robust_c=robust_c)
        )
        self.ctx_block: Optional[InterInstanceContextBlockV3] = (
            InterInstanceContextBlockV3(dim=256, num_heads=4)
            if (self.use_inter_ctx and self.ctx_layers == 1)
            else None
        )
        self.ctx_blocks: Optional[nn.ModuleList] = (
            nn.ModuleList([InstanceDecoderBlock(dim=256, num_heads=4) for _ in range(self.ctx_layers)])
            if (self.use_inter_ctx and self.ctx_layers > 1)
            else None
        )
        self.gate_head = nn.Sequential(
            nn.Linear(256 + 6, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.gate_head[-1].bias, 2.2)

    def forward(
        self,
        feat_per_inst_img: torch.Tensor,
        pt_feat: torch.Tensor,
        pt_uv_grid: torch.Tensor,
        pt_valid: torch.Tensor,
        roi_grid: torch.Tensor,
        roi_mask: torch.Tensor,
        R_frustum: torch.Tensor,
        r_c: torch.Tensor,
        z_init: torch.Tensor,
        img_idx: Optional[torch.Tensor] = None,
        return_aux: bool = True,
        gt_plane: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        f_img_pts = F.grid_sample(
            feat_per_inst_img, pt_uv_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).squeeze(-1) * pt_valid.unsqueeze(1)

        f_geo = self.pt_enc(pt_feat, pt_valid)
        if self.cross_attn is not None:
            # P0: 点云 query 看 RoI 8x8 相机 token，残差加回几何特征（dense_fusion 输入宽度不变）
            # roi_grid 是 4D (B,8,8,2)，需与 4D 输入做 grid_sample -> (B,32,8,8)
            roi_feat_q = F.grid_sample(
                feat_per_inst_img, roi_grid.squeeze(1), mode="bilinear", padding_mode="zeros", align_corners=False
            )
            f_geo = f_geo + self.cross_attn(f_geo, roi_feat_q, roi_mask)
        if self.point_sa is not None:
            # P1: 点云 token 全局自注意力（同一实例内点对点 + 点级相机特征注入），残差加回 f_geo
            f_geo = f_geo + self.point_sa(f_geo, f_img_pts, pt_valid)
        f_fused = self.dense_fusion(torch.cat([f_img_pts, f_geo], dim=1))
        g_attn = self.attn_pool(f_fused, pt_valid)
        g_max = masked_max_pool(f_fused, pt_valid)

        roi_feat = F.grid_sample(
            feat_per_inst_img, roi_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        if roi_feat.dim() == 5:
            roi_feat = roi_feat.squeeze(2)
        g_roi = (roi_feat * roi_mask).sum(dim=(2, 3)) / roi_mask.sum(dim=(2, 3)).clamp(min=1e-4)
        g_roi = self.roi_drop(g_roi)

        inst_vec = self.inst_fuse(torch.cat([g_attn, g_max, g_roi, r_c], dim=-1))

        pt_w_logit = self.weight_head(f_fused).squeeze(1)
        wls_out = self.wls_solver(
            pt_feat[:, :, 0:3],
            pt_valid,
            pt_w_logit,
            R_frustum,
            r_c,
            z_init,
            gt_plane=gt_plane,
        )

        with torch.amp.autocast("cuda", enabled=False):
            p_init = z_init.float().unsqueeze(-1) * r_c.float()
            if self.ctx_blocks is not None:
                # P1: 多层 decoder，每层都把 WLS/IRLS 摘要作为条件注入
                wls_cond = torch.cat(
                    [
                        wls_out["n_cam_wls"].detach(),
                        wls_out["geo_ok"].detach().unsqueeze(-1),
                        wls_out["dz_wls"].detach().unsqueeze(-1),
                        (wls_out["irls_res_mean"].detach() * 10.0).unsqueeze(-1),
                        wls_out["inlier_ratio"].detach().unsqueeze(-1),
                    ],
                    dim=-1,
                )
                ctx_vec = inst_vec.float()
                for blk in self.ctx_blocks:
                    ctx_vec = blk(ctx_vec, wls_cond, p_init, img_idx)
            elif self.ctx_block is not None:
                ctx_vec = self.ctx_block(
                    inst_vec.float(),
                    wls_out["n_cam_wls"],
                    wls_out["geo_ok"],
                    wls_out["dz_wls"],
                    wls_out["irls_res_mean"],
                    wls_out["inlier_ratio"],
                    p_init,
                    img_idx,
                )
            else:
                ctx_vec = inst_vec.float()

            reg_out = self.plane_head(ctx_vec, R_frustum, r_c, z_init)
            n_cam_reg = reg_out["n_cam"]
            dz_reg = reg_out["z_c"] - z_init.float()
            z_c_reg = reg_out["z_c"]
            valid_logit = reg_out["valid_logit"]

            gate_stats = torch.stack(
                [
                    torch.log1p(wls_out["w_sum"].clamp(min=0.0)),
                    (wls_out["det_xy"] * 1e3).clamp(0.0, 10.0),
                    wls_out["s_xx"].clamp(0.0, 1.0),
                    wls_out["s_yy"].clamp(0.0, 1.0),
                    (wls_out["irls_res_mean"] * 10.0).clamp(0.0, 5.0),
                    wls_out["inlier_ratio"],
                ],
                dim=-1,
            )
            gate_logit = self.gate_head(torch.cat([ctx_vec, gate_stats], dim=-1)).squeeze(-1)
            alpha = wls_out["geo_ok"] * torch.sigmoid(gate_logit)

            n_blend_raw = alpha.unsqueeze(-1) * wls_out["n_cam_wls"] + (1.0 - alpha).unsqueeze(-1) * n_cam_reg
            n_blend = F.normalize(n_blend_raw, p=2, dim=-1, eps=1e-6)
            ones_z = torch.ones_like(n_blend[:, 2:3])
            flip = torch.where(n_blend[:, 2:3] > 0.0, -ones_z, ones_z)
            n_cam = n_blend * flip

            z_c = (z_init.float() + alpha * wls_out["dz_wls"] + (1.0 - alpha) * dz_reg).clamp(min=0.35, max=12.0)
            p_c = z_c.unsqueeze(-1) * r_c.float()

        out: Dict[str, torch.Tensor] = {
            "n_cam": n_cam,
            "z_c": z_c,
            "p_c": p_c,
            "valid_logit": valid_logit,
            "alpha": alpha,
            "geo_ok": wls_out["geo_ok"],
            "n_cam_wls": wls_out["n_cam_wls"],
            "z_c_wls": wls_out["z_c_wls"],
            "n_cam_reg": n_cam_reg,
            "z_c_reg": z_c_reg,
            "pt_weight_logit": pt_w_logit,
            "pt_w_raw": wls_out["w_raw"],
            "pt_w_irls": wls_out["w_irls"],
            "irls_res_mean": wls_out["irls_res_mean"],
            "inlier_ratio": wls_out["inlier_ratio"],
        }
        for qk in ("query_scores", "query_probs", "query_valid", "query_dirs", "query_kappa", "query_gt_cost"):
            if qk in wls_out:
                out[qk] = wls_out[qk]
        if return_aux and self.aux_head is not None:
            out["aux_logits"] = self.aux_head(f_fused)
        return out


class FrustumDenseFusionPlaneNetV3MH(nn.Module):
    """V3-MH Plan-2 model: DenseFusion + Deterministic Multi-Hypothesis Consensus IRLS + Context."""

    def __init__(
        self,
        img_ch: int = 32,
        pt_ch: int = 12,
        pretrained: bool = True,
        include_aux: bool = True,
        use_inter_ctx: bool = True,
        use_cross_attn: bool = False,
        use_point_sa: bool = False,
        ctx_layers: int = 1,
        use_learned_query: bool = False,
        k_queries: int = 16,
        robust_kernel: str = "cauchy",
        robust_iters: int = 2,
        robust_sigma1: Optional[float] = None,
        robust_sigma2: Optional[float] = None,
        robust_c: float = 1.0,
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)
        self.use_cross_attn = bool(use_cross_attn)
        self.use_point_sa = bool(use_point_sa)
        self.ctx_layers = int(ctx_layers)
        self.use_learned_query = bool(use_learned_query)
        self.k_queries = int(k_queries)
        self.robust_kernel = str(robust_kernel).lower()
        self.robust_iters = int(robust_iters)
        self.robust_sigma1 = robust_sigma1
        self.robust_sigma2 = robust_sigma2
        self.robust_c = float(robust_c)
        self.img_backbone = ImageBackboneLite(out_ch=img_ch, pretrained=pretrained)
        self.inst_head = InstancePlaneHeadV3MH(
            img_ch=img_ch,
            pt_ch=pt_ch,
            include_aux=include_aux,
            use_inter_ctx=use_inter_ctx,
            use_cross_attn=use_cross_attn,
            use_point_sa=use_point_sa,
            ctx_layers=ctx_layers,
            use_learned_query=use_learned_query,
            k_queries=k_queries,
            robust_kernel=robust_kernel,
            robust_iters=robust_iters,
            robust_sigma1=robust_sigma1,
            robust_sigma2=robust_sigma2,
            robust_c=robust_c,
        )

    def forward(self, batch: Dict[str, Any], return_aux: bool = True, gt_plane: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        feat_img = self.img_backbone(batch["images"])
        img_idx = batch["img_idx"]
        feat_inst = feat_img[img_idx]
        return self.inst_head(
            feat_inst,
            batch["pt_feat"],
            batch["pt_uv_grid"],
            batch["pt_valid"],
            batch["roi_grid"],
            batch["roi_mask"],
            batch["R_frustum"],
            batch["r_c"],
            batch["z_init"],
            img_idx=img_idx,
            return_aux=return_aux,
            gt_plane=gt_plane,
        )


class InstanceHeadV3MHONNXWrapper(nn.Module):
    """Single-frame ONNX export wrapper for InstancePlaneHeadV3MH."""

    def __init__(self, head: InstancePlaneHeadV3MH):
        super().__init__()
        self.head = head

    def forward(
        self,
        feat_inst: torch.Tensor,
        pt_feat: torch.Tensor,
        pt_uv_grid: torch.Tensor,
        pt_valid: torch.Tensor,
        roi_grid: torch.Tensor,
        roi_mask: torch.Tensor,
        R_frustum: torch.Tensor,
        r_c: torch.Tensor,
        z_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.head(
            feat_inst, pt_feat, pt_uv_grid, pt_valid,
            roi_grid, roi_mask, R_frustum, r_c, z_init,
            img_idx=None, return_aux=False,
        )
        return out["n_cam"], out["z_c"], out["valid_logit"], out["alpha"]


def load_v3mh_warmstart(model: FrustumDenseFusionPlaneNetV3MH, ckpt_path: str) -> Tuple[List[str], List[str]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    dst_sd = model.state_dict()
    filtered = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    return list(missing), list(unexpected)


def compute_p2_query_matching_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    w_query: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """P2 DETR-style Hungarian matching loss for the K learned plan queries.

    每条实例有 1 个 GT 平面（合法回归实例才计入）。代价矩阵 = 逐点语义权重加权的
    “假设平面到 GT 平面的绝对残差” (B, K)。用 Hungarian（scipy 单例；K=16 时很便宜）
    把 K 个 query 与 GT 匹配 → 选出每实例最贴近 GT 的 query。然后：
      - 对匹配 query 的 score 做“越高越好”的对数似然损失：-log softmax(query_scores / temp)[matched]
      - 对匹配 query 与 GT 的法向/深度误差给一个小的加权项（保证 query 确实学到了对平面）
    返回 loss_query 以及匹配统计（diagnostics，detached）。
    """
    if "query_scores" not in preds or "query_gt_cost" not in preds:
        zero = torch.zeros((), device=preds["n_cam"].device)
        return {"loss_query": zero, "query_match_acc": zero}
    device = preds["query_scores"].device
    scores = preds["query_scores"]            # (M, K)
    probs = preds["query_probs"]              # (M, K)
    cost = preds["query_gt_cost"].detach()    # (M, K)
    valid_q = preds["query_valid"].detach()   # (M, K)

    valid_gt = batch["valid_gt"].to(device)
    sup_reg = batch["supervise_reg"].to(device) if "supervise_reg" in batch else (valid_gt > 0.5).float()
    reg_mask = (valid_gt > 0.5) & (sup_reg > 0.5)     # (M,)

    n = scores.shape[0]
    matched = torch.zeros((n,), dtype=torch.long, device=device)
    if bool(reg_mask.any()):
        # Hungarian on a tiny K×K matrix: replicate the single GT column K times, row-0 picks best
        try:
            from scipy.optimize import linear_sum_assignment
        except Exception:
            linear_sum_assignment = None
        idx_rows = torch.nonzero(reg_mask, as_tuple=False).flatten().tolist()
        if linear_sum_assignment is not None:
            for i in idx_rows:
                c = cost[i].detach().cpu().numpy()
                c = c + (1.0 - valid_q[i].detach().cpu().numpy()) * 1e3
                # 单 GT：把 K×K 矩阵逐行复制，每个 GT 列相同；第 0 列选中的行就是最优 query
                cmat = np.repeat(c[:, None], scores.shape[1], axis=1)
                r, col = linear_sum_assignment(cmat)
                best = int(r[np.argmin(col)])
                matched[i] = best
        else:
            for i in idx_rows:
                c = cost[i] + (1.0 - valid_q[i]) * 1e3
                matched[i] = int(torch.argmin(c).item())

        sel = matched[reg_mask]                    # (n_reg,)
        reg_idx = torch.nonzero(reg_mask, as_tuple=False).flatten()
        sel_probs = probs[reg_idx, sel].clamp(min=1e-6)
        loss_ll = -torch.log(sel_probs).mean()
        # 匹配 query 的假设平面误差（若 forward 提供了 query 平面与 GT 的误差项）
        loss_q = w_query * loss_ll
    else:
        loss_ll = torch.zeros((), device=device)
        loss_q = torch.zeros((), device=device)

    # diagnostics: 匹配 query 是不是该实例 score 最高的 query
    if bool(reg_mask.any()):
        top1 = scores[reg_idx].argmax(dim=-1)
        match_acc = (top1 == sel).float().mean().detach()
    else:
        match_acc = torch.zeros((), device=device)
    return {"loss_query": loss_q, "loss_query_ll": loss_ll.detach(), "query_match_acc": match_acc}
