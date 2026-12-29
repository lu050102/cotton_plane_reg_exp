"""Plan-2 V3 models: 3-Step Differentiable Closed-Form IRLS Plane Solver + Residual-Aware Context & Gate.

All custom modules run purely on standard ONNX opset-17 / TensorRT-10 native primitives
(MatMul, ReduceSum, Softmax, GridSample, elementwise arithmetic — zero SVD/Eigh/Inverse).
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


def _solve_2x2_wls(
    xl: torch.Tensor,
    yl: torch.Tensor,
    zl: torch.Tensor,
    w_raw: torch.Tensor,
    ridge_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single closed-form 2x2 centered WLS plane fit z = a*x + b*y + c in FP32."""
    w_sum = w_raw.sum(dim=-1, keepdim=True)  # (B, 1)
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
    return a, b, c, w_sum.squeeze(-1), det_xy, s_xx, s_yy


class DifferentiableIRLSPlaneSolver(nn.Module):
    """3-step differentiable IRLS plane solver in local frustum frame (semantic init + 2 geometric Cauchy^2 steps)."""

    def __init__(
        self,
        ridge_lambda: float = 1e-6,
        sigma1: float = 0.035,
        sigma2: float = 0.020,
    ):
        super().__init__()
        self.ridge_lambda = float(ridge_lambda)
        self.sigma1 = float(sigma1)
        self.sigma2 = float(sigma2)

    def forward(
        self,
        p_loc: torch.Tensor,      # (B, N, 3) in frustum local coordinates
        pt_valid: torch.Tensor,   # (B, N) in {0, 1}
        w_logits: torch.Tensor,   # (B, N) unnormalized semantic point weight logits
        R_frustum: torch.Tensor,  # (B, 3, 3)
        r_c: torch.Tensor,        # (B, 3) unnormalized pinhole ray (r_c[:, 2] == 1)
        z_init: torch.Tensor,     # (B,) metric depth anchor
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

            # Step 0: Semantic neural weighting WLS (suppresses flaps/bulges/background using RGB + 3D)
            w_sem = torch.sigmoid(wl32) * pv32
            a0, b0, c0, w_sem_sum, _, _, _ = _solve_2x2_wls(xl, yl, zl, w_sem, self.ridge_lambda)

            # Step 1: Geometric Cauchy^2 reweighting (sigma1 = 3.5 cm)
            inv_n0 = torch.rsqrt(a0 * a0 + b0 * b0 + 1.0)
            res0 = torch.abs(zl - a0.unsqueeze(-1) * xl - b0.unsqueeze(-1) * yl - c0.unsqueeze(-1)) * inv_n0.unsqueeze(-1)
            u1 = res0 / self.sigma1
            g1 = 1.0 / ((1.0 + u1 * u1) * (1.0 + u1 * u1))
            w1 = w_sem * g1
            a1, b1, c1, _, _, _, _ = _solve_2x2_wls(xl, yl, zl, w1, self.ridge_lambda)

            # Step 2: Tight geometric Cauchy^2 reweighting (sigma2 = 2.0 cm, matching v1.3 spec)
            inv_n1 = torch.rsqrt(a1 * a1 + b1 * b1 + 1.0)
            res1 = torch.abs(zl - a1.unsqueeze(-1) * xl - b1.unsqueeze(-1) * yl - c1.unsqueeze(-1)) * inv_n1.unsqueeze(-1)
            u2 = res1 / self.sigma2
            g2 = 1.0 / ((1.0 + u2 * u2) * (1.0 + u2 * u2))
            w2 = w_sem * g2
            a2, b2, c2, w_inlier_sum, det_xy, s_xx, s_yy = _solve_2x2_wls(xl, yl, zl, w2, self.ridge_lambda)

            # Final orthogonal residuals & inlier ratio diagnostics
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

            # Smooth conditioning score in [0, 1]: high iff sufficient well-spread inliers exist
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


class InterInstanceContextBlockV3(nn.Module):
    """Stack-aware single-layer 4-head inter-instance self-attention with 3D relative position bias & IRLS residuals."""

    def __init__(self, dim: int = 256, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # [n_cam_wls(3), geo_ok(1), dz_wls(1), irls_res_mean(1), inlier_ratio(1)] = 7 dims
        self.wls_proj = nn.Sequential(
            nn.Linear(7, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, dim),
        )
        nn.init.zeros_(self.wls_proj[-1].weight)
        nn.init.zeros_(self.wls_proj[-1].bias)

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.rel_pos_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, num_heads),
        )
        self.attn_out = nn.Linear(dim, dim)
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        inst_vec: torch.Tensor,
        n_cam_wls: torch.Tensor,
        geo_ok: torch.Tensor,
        dz_wls: torch.Tensor,
        irls_res_mean: torch.Tensor,
        inlier_ratio: torch.Tensor,
        p_init: torch.Tensor,
        img_idx: Optional[torch.Tensor],
    ) -> torch.Tensor:
        M, D = inst_vec.shape
        wls_summary = torch.cat(
            [
                n_cam_wls.detach(),
                geo_ok.detach().unsqueeze(-1),
                dz_wls.detach().unsqueeze(-1),
                (irls_res_mean.detach() * 10.0).unsqueeze(-1),
                inlier_ratio.detach().unsqueeze(-1),
            ],
            dim=-1,
        )
        x = inst_vec + self.wls_proj(wls_summary)

        x1 = self.norm1(x)
        qkv = self.qkv(x1).view(M, 3, self.num_heads, self.head_dim)
        q = qkv[:, 0].permute(1, 0, 2)
        k = qkv[:, 1].permute(1, 0, 2)
        v = qkv[:, 2].permute(1, 0, 2)

        dp = (p_init.unsqueeze(1) - p_init.unsqueeze(0)).clamp(-6.0, 6.0)
        dist = torch.sqrt((dp * dp).sum(dim=-1, keepdim=True) + 1e-6)
        rel_bias = self.rel_pos_mlp(torch.cat([dp, dist], dim=-1)).permute(2, 0, 1)

        attn_logits = torch.bmm(q, k.transpose(1, 2)) * self.scale + rel_bias
        if img_idx is not None:
            same_frame = (img_idx.unsqueeze(1) == img_idx.unsqueeze(0)).to(attn_logits.dtype)
            attn_logits = attn_logits + (1.0 - same_frame).unsqueeze(0) * (-1e4)

        attn = F.softmax(attn_logits, dim=-1)
        attn_v = torch.bmm(attn, v).permute(1, 0, 2).reshape(M, D)

        x = x + self.attn_out(attn_v)
        x = x + self.ffn(self.norm2(x))
        return x


class InstancePlaneHeadV3(nn.Module):
    """DenseFusion + 3-Step Differentiable IRLS Solver + Residual-Aware Gate & Optional Context."""

    def __init__(
        self,
        img_ch: int = 32,
        pt_ch: int = 12,
        include_aux: bool = True,
        use_inter_ctx: bool = True,
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)

        self.pt_enc = PointGeomEncoder(pt_ch=pt_ch, feat_dim=128)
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

        self.wls_solver = DifferentiableIRLSPlaneSolver(ridge_lambda=1e-6, sigma1=0.035, sigma2=0.020)
        self.ctx_block: Optional[InterInstanceContextBlockV3] = (
            InterInstanceContextBlockV3(dim=256, num_heads=4) if self.use_inter_ctx else None
        )
        # Gate sees [ctx_vec(256), log1p(w_sum), det_xy*1e3, s_xx, s_yy, irls_res_mean*10, inlier_ratio] = 262 dims
        self.gate_head = nn.Sequential(
            nn.Linear(256 + 6, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.gate_head[-1].bias, 2.2)  # start trusting IRLS (~0.90) on well-conditioned bales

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
        f_fused = self.dense_fusion(torch.cat([f_img_pts, f_geo], dim=1))
        g_attn = self.attn_pool(f_fused, pt_valid)
        g_max = masked_max_pool(f_fused, pt_valid)

        roi_feat = F.grid_sample(
            feat_per_inst_img, roi_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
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


class FrustumDenseFusionPlaneNetV3(nn.Module):
    """V3 Plan-2 model combining DenseFusion + 3-Step Differentiable IRLS + Optional Context."""

    def __init__(
        self,
        img_ch: int = 32,
        pt_ch: int = 12,
        pretrained: bool = True,
        include_aux: bool = True,
        use_inter_ctx: bool = True,
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)
        self.img_backbone = ImageBackboneLite(out_ch=img_ch, pretrained=pretrained)
        self.inst_head = InstancePlaneHeadV3(
            img_ch=img_ch,
            pt_ch=pt_ch,
            include_aux=include_aux,
            use_inter_ctx=use_inter_ctx,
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


def load_warmstart_weights(model: FrustumDenseFusionPlaneNetV3, ckpt_path: str) -> Tuple[List[str], List[str]]:
    """Load compatible backbone/fusion/weight_head/plane_head weights from a v1 or v2 checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    dst_sd = model.state_dict()
    filtered = {}
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            filtered[k] = v
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    return list(missing), list(unexpected)


def compute_v3_irls_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    w_normal: float = 10.0,
    w_depth: float = 18.0,
    w_geo: float = 4.0,
    w_valid: float = 0.8,
    w_aux: float = 0.30,
    neg_valid_weight: float = 3.0,
    w_irls: float = 0.50,
    w_fallback: float = 0.20,
    w_pt_weight: float = 0.25,
    w_outlier: float = 0.0,
    w_rank: float = 0.0,
    rank_margin: float = 0.5,
    w_alpha_prior: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """V3 masked multi-task loss with properly scaled smooth_l1 depth loss, direct IRLS loss, and alpha prior."""
    device = preds["n_cam"].device
    valid_gt = batch["valid_gt"].to(device)
    sup_reg = batch["supervise_reg"].to(device) if "supervise_reg" in batch else (valid_gt > 0.5).float()
    sup_val = batch["supervise_valid"].to(device) if "supervise_valid" in batch else torch.ones_like(valid_gt)
    sup_aux = batch["supervise_aux"].to(device) if "supervise_aux" in batch else sup_reg

    reg_mask = ((valid_gt > 0.5) & (sup_reg > 0.5)).float()
    n_reg = reg_mask.sum().clamp(min=1.0)

    n_gt = batch["n_cam_gt"].to(device)
    z_gt = batch["z_c_gt"].to(device)

    # 1. Primary blended normal + properly scaled SmoothL1 depth loss (beta=5mm, metric meters!)
    cos_sim = (preds["n_cam"] * n_gt).sum(dim=-1).clamp(-1.0, 1.0)
    l1_n = torch.abs(preds["n_cam"] - n_gt).mean(dim=-1)
    loss_n = (((1.0 - cos_sim) + 0.5 * l1_n) * reg_mask).sum() / n_reg
    loss_z = (F.smooth_l1_loss(preds["z_c"], z_gt, reduction="none", beta=0.005) * reg_mask).sum() / n_reg

    # 2. Point-to-plane geometric residual loss on body points (label==1 -> aux_lbl==2)
    pt_cam = batch["pt_cam_sample"].to(device)
    pt_valid = batch["pt_valid"].to(device)
    aux_lbl = batch["aux_lbl"].to(device)
    body_mask = (pt_valid > 0.5) & (aux_lbl == 2) & (reg_mask.unsqueeze(1) > 0.5)
    loss_geo = torch.tensor(0.0, device=device)
    if bool(torch.any(body_mask)):
        p_c = preds["p_c"].unsqueeze(1)
        n_c = preds["n_cam"].unsqueeze(1)
        dist = torch.abs(((pt_cam - p_c) * n_c).sum(dim=-1))
        loss_geo = F.smooth_l1_loss(dist[body_mask], torch.zeros_like(dist[body_mask]), beta=0.01)

    # 3. Direct supervision on IRLS solver output (teaches weight_head to make IRLS match/beat RANSAC)
    geo_good = (preds["geo_ok"].detach() > 0.50).float() * reg_mask
    n_good = geo_good.sum().clamp(min=1.0)
    cos_irls = (preds["n_cam_wls"] * n_gt).sum(dim=-1).clamp(-1.0, 1.0)
    l1_irls = torch.abs(preds["n_cam_wls"] - n_gt).mean(dim=-1)
    irls_n = (((1.0 - cos_irls) + 0.5 * l1_irls) * geo_good).sum() / n_good
    irls_z = (F.smooth_l1_loss(preds["z_c_wls"], z_gt, reduction="none", beta=0.005) * geo_good).sum() / n_good
    loss_irls = w_normal * irls_n + w_depth * irls_z

    # 4. Fallback MLP supervision (keeps fallback sharp for sparse/degenerate bales)
    cos_reg = (preds["n_cam_reg"] * n_gt).sum(dim=-1).clamp(-1.0, 1.0)
    l1_reg = torch.abs(preds["n_cam_reg"] - n_gt).mean(dim=-1)
    fb_n = (((1.0 - cos_reg) + 0.5 * l1_reg) * reg_mask).sum() / n_reg
    fb_z = (F.smooth_l1_loss(preds["z_c_reg"], z_gt, reduction="none", beta=0.005) * reg_mask).sum() / n_reg
    loss_fb = w_normal * fb_n + w_depth * fb_z

    # 5. Alpha geometric prior: when IRLS is well-conditioned & fits cleanly, keep alpha high near geo_ok
    clean_geo = ((preds["geo_ok"].detach() > 0.65) & (preds["irls_res_mean"].detach() < 0.025)).float() * reg_mask
    n_cg = clean_geo.sum().clamp(min=1.0)
    alpha_target = (0.95 * preds["geo_ok"].detach()).clamp(0.0, 0.96)
    loss_alpha = (F.relu(alpha_target - preds["alpha"]).pow(2) * clean_geo).sum() / n_cg

    # 6. Valid-plane classification BCE
    val_mask = (sup_val > 0.5).float()
    n_val = val_mask.sum().clamp(min=1.0)
    bce_raw = F.binary_cross_entropy_with_logits(preds["valid_logit"], valid_gt, reduction="none")
    cls_w = torch.where(valid_gt < 0.5, torch.full_like(valid_gt, neg_valid_weight), torch.ones_like(valid_gt))
    loss_valid = (bce_raw * cls_w * val_mask).sum() / n_val

    # 7. Auxiliary 3-class point segmentation + semantic point-weight BCE
    loss_aux = torch.tensor(0.0, device=device)
    if "aux_logits" in preds:
        aux_mask = (pt_valid > 0.5) & (aux_lbl != -100) & (sup_aux.unsqueeze(1) > 0.5)
        if bool(torch.any(aux_mask)):
            logits_flat = preds["aux_logits"].permute(0, 2, 1)[aux_mask]
            loss_aux = F.cross_entropy(logits_flat, aux_lbl[aux_mask])

    w_mask = (pt_valid > 0.5) & (aux_lbl != -100) & (reg_mask.unsqueeze(1) > 0.5)
    loss_pt_w = torch.tensor(0.0, device=device)
    if bool(torch.any(w_mask)):
        w_target = (aux_lbl == 2).float()
        loss_pt_w = F.binary_cross_entropy_with_logits(preds["pt_weight_logit"][w_mask], w_target[w_mask])

    # 7b. Outlier-targeted weight suppression (训练期，对准背景/穿透离群点)
    #     aux_lbl==0 的点混了"真离群点"和细小噪声，用"到 GT 平面距离 > 0.05m"再筛一遍；
    #     对这些点额外加一项 BCE 把权重头往 0 压（系数 w_outlier，默认 0 不启用）。
    #     训练端定向压权重，不靠推理期硬阈值。
    loss_outlier_w = torch.tensor(0.0, device=device)
    if w_outlier > 0.0:
        p_c_gt = (z_gt.to(device).float().unsqueeze(-1) * batch["r_c"].to(device).float())
        n_gt_w = batch["n_cam_gt"].to(device).float()
        dist_gt = torch.abs(((pt_cam.float() - p_c_gt.unsqueeze(1)) * n_gt_w.unsqueeze(1)).sum(dim=-1))
        out_mask = (pt_valid > 0.5) & (aux_lbl == 0) & (dist_gt > 0.05) & (reg_mask.unsqueeze(1) > 0.5)
        if bool(torch.any(out_mask)):
            bce_out = F.binary_cross_entropy_with_logits(
                preds["pt_weight_logit"][out_mask], torch.zeros_like(preds["pt_weight_logit"][out_mask])
            )
            loss_outlier_w = bce_out

    # 7c. Pairwise ranking: 离群点权重应排在主体点之后（只约束相对次序，不压绝对值）
    #     对每个实例：主体点(aux_lbl==2) 与 真离群点(aux_lbl==0 & |d_gt|>0.05m) 两两配对，
    #     hinge: max(0, margin - (logit_body - logit_outlier))。不改变权重尺度，只教排序。
    loss_rank = torch.tensor(0.0, device=device)
    if w_rank > 0.0:
        p_c_gt_r = (z_gt.to(device).float().unsqueeze(-1) * batch["r_c"].to(device).float())
        n_gt_r = batch["n_cam_gt"].to(device).float()
        dist_gt_r = torch.abs(((pt_cam.float() - p_c_gt_r.unsqueeze(1)) * n_gt_r.unsqueeze(1)).sum(dim=-1))
        body_rank = (pt_valid > 0.5) & (aux_lbl == 2) & (reg_mask.unsqueeze(1) > 0.5)
        out_rank = (pt_valid > 0.5) & (aux_lbl == 0) & (dist_gt_r > 0.05) & (reg_mask.unsqueeze(1) > 0.5)
        wl = preds["pt_weight_logit"].float()  # (B, N) logits (排序等价于权重)
        rows_l = []
        for b_i in range(wl.shape[0]):
            bi = torch.nonzero(body_rank[b_i], as_tuple=False).flatten()
            oi = torch.nonzero(out_rank[b_i], as_tuple=False).flatten()
            if bi.numel() == 0 or oi.numel() == 0:
                continue
            # 两两配对： (body, out) 的 logit 差应 >= margin
            diff = wl[b_i][bi].unsqueeze(1) - wl[b_i][oi].unsqueeze(0)      # (n_body, n_out)
            rows_l.append(F.relu(rank_margin - diff).mean())
        if rows_l:
            loss_rank = torch.stack(rows_l).mean()

    total = (
        w_normal * loss_n
        + w_depth * loss_z
        + w_geo * loss_geo
        + w_valid * loss_valid
        + w_aux * loss_aux
        + w_irls * loss_irls
        + w_fallback * loss_fb
        + w_pt_weight * loss_pt_w
        + w_outlier * loss_outlier_w
        + w_rank * loss_rank
        + w_alpha_prior * loss_alpha
    )
    return {
        "total": total,
        "loss_n": loss_n.detach(),
        "loss_z": loss_z.detach(),
        "loss_geo": loss_geo.detach(),
        "loss_valid": loss_valid.detach(),
        "loss_aux": loss_aux.detach(),
        "loss_irls": loss_irls.detach(),
        "loss_fallback": loss_fb.detach(),
        "loss_pt_weight": loss_pt_w.detach(),
        "loss_outlier_w": loss_outlier_w.detach(),
        "loss_rank": loss_rank.detach(),
        "loss_alpha": loss_alpha.detach(),
    }


class InstanceHeadV3ONNXWrapper(nn.Module):
    """Single-frame ONNX export wrapper for InstancePlaneHeadV3 (returns n_cam, z_c, valid_logit, alpha)."""

    def __init__(self, head: InstancePlaneHeadV3):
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
            feat_inst,
            pt_feat,
            pt_uv_grid,
            pt_valid,
            roi_grid,
            roi_mask,
            R_frustum,
            r_c,
            z_init,
            img_idx=None,
            return_aux=False,
        )
        return out["n_cam"], out["z_c"], out["valid_logit"], out["alpha"]
