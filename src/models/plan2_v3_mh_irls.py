"""Plan-2 V3-MH models: Deterministic Multi-Hypothesis Consensus (Subsets + Minimal 3-Pt Triplets) + 2-Step IRLS.

100% deterministic, zero randomness, pure ONNX opset-17 native primitives (dynamo=False clean:
TopK, Gather, Cross/elementwise arithmetic, ReduceSum, Softmax, MatMul — zero SVD/Eigh/Inverse).
Achieves RANSAC-level 50%+ breakdown point against high-leverage oblique background points while
preserving RGB+3D semantic suppression against >50% front-bulge flaps.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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
    ):
        super().__init__()
        self.ridge_lambda = float(ridge_lambda)
        self.sigma_c = float(sigma_c)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)
        self.consensus_temp = float(consensus_temp)

    def forward(
        self,
        p_loc: torch.Tensor,      # (B, N, 3)
        pt_valid: torch.Tensor,   # (B, N)
        w_logits: torch.Tensor,   # (B, N)
        R_frustum: torch.Tensor,  # (B, 3, 3)
        r_c: torch.Tensor,        # (B, 3)
        z_init: torch.Tensor,     # (B,)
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
            inv_n0 = torch.rsqrt(a0 * a0 + b0 * b0 + 1.0)
            r0 = torch.abs(zl - a0.unsqueeze(-1) * xl - b0.unsqueeze(-1) * yl - c0.unsqueeze(-1)) * inv_n0.unsqueeze(-1)
            u1 = r0 / self.sigma1
            w1 = w_sem / ((1.0 + u1 * u1) * (1.0 + u1 * u1))
            a1, b1, c1, _, _, _, _ = _solve_2x2_wls(xl, yl, zl, w1, self.ridge_lambda)

            inv_n1 = torch.rsqrt(a1 * a1 + b1 * b1 + 1.0)
            r1 = torch.abs(zl - a1.unsqueeze(-1) * xl - b1.unsqueeze(-1) * yl - c1.unsqueeze(-1)) * inv_n1.unsqueeze(-1)
            u2 = r1 / self.sigma2
            w2 = w_sem / ((1.0 + u2 * u2) * (1.0 + u2 * u2))
            a2, b2, c2, w_inlier_sum, det_xy, s_xx, s_yy = _solve_2x2_wls(xl, yl, zl, w2, self.ridge_lambda)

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


class InstancePlaneHeadV3MH(nn.Module):
    """DenseFusion + Multi-Hypothesis Consensus IRLS + Residual-Aware Gate & Inter-Instance Context."""

    def __init__(
        self,
        img_ch: int = 32,
        pt_ch: int = 12,
        include_aux: bool = True,
        use_inter_ctx: bool = True,
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)
        self.use_cross_attn = bool(use_cross_attn)

        self.pt_enc = PointGeomEncoder(pt_ch=pt_ch, feat_dim=128)
        self.cross_attn: Optional[CrossModalCrossAttention] = (
            CrossModalCrossAttention(q_dim=128, kv_dim=img_ch, num_heads=4, pe_dim=4) if self.use_cross_attn else None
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

        self.wls_solver = DifferentiableMultiHypIRLSSolver()
        self.ctx_block: Optional[InterInstanceContextBlockV3] = (
            InterInstanceContextBlockV3(dim=256, num_heads=4) if self.use_inter_ctx else None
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
        )

        with torch.amp.autocast("cuda", enabled=False):
            p_init = z_init.float().unsqueeze(-1) * r_c.float()
            if self.ctx_block is not None:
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
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)
        self.use_cross_attn = bool(use_cross_attn)
        self.img_backbone = ImageBackboneLite(out_ch=img_ch, pretrained=pretrained)
        self.inst_head = InstancePlaneHeadV3MH(
            img_ch=img_ch,
            pt_ch=pt_ch,
            include_aux=include_aux,
            use_inter_ctx=use_inter_ctx,
            use_cross_attn=use_cross_attn,
        )

    def forward(self, batch: Dict[str, Any], return_aux: bool = True) -> Dict[str, torch.Tensor]:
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
