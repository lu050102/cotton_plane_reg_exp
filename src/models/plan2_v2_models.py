"""Plan-2 V2 models: Differentiable Centered-WLS Plane Solver + Stack Inter-Instance Context.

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
from src.real_dataset import compute_masked_plan2_loss


class DifferentiableWeightedPlaneSolver(nn.Module):
    """Differentiable closed-form 2x2 centered weighted least-squares plane solver in local frustum frame."""

    def __init__(self, ridge_lambda: float = 1e-6):
        super().__init__()
        self.ridge_lambda = float(ridge_lambda)

    def forward(
        self,
        p_loc: torch.Tensor,      # (B, N, 3) in frustum local coordinates
        pt_valid: torch.Tensor,   # (B, N) in {0, 1}
        w_logits: torch.Tensor,   # (B, N) unnormalized point weight logits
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

            w_raw = torch.sigmoid(wl32) * pv32
            w_sum = w_raw.sum(dim=-1, keepdim=True)  # (B, 1)
            w = w_raw / w_sum.clamp(min=1e-4)

            xl = p32[:, :, 0]
            yl = p32[:, :, 1]
            zl = p32[:, :, 2]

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
            lam = self.ridge_lambda
            denom = ((s_xx + lam) * (s_yy + lam) - s_xy * s_xy).clamp(min=1e-9)

            a = (((s_yy + lam) * s_xz - s_xy * s_yz) / denom).clamp(-5.0, 5.0)
            b = (((s_xx + lam) * s_yz - s_xy * s_xz) / denom).clamp(-5.0, 5.0)

            mx1 = mx.squeeze(-1)
            my1 = my.squeeze(-1)
            mz1 = mz.squeeze(-1)
            c = mz1 - a * mx1 - b * my1

            r_norm = torch.linalg.norm(rc32, dim=-1).clamp(min=1e-4)
            dz_wls = (c / r_norm).clamp(-1.0, 1.0)
            z_c_wls = (zi32 + dz_wls).clamp(min=0.35, max=12.0)

            neg_ones = -torch.ones_like(a)
            n_loc_raw = torch.stack([a, b, neg_ones], dim=-1)
            n_loc_wls = F.normalize(n_loc_raw, p=2, dim=-1, eps=1e-6)
            n_cam_raw = torch.bmm(R32.transpose(1, 2), n_loc_wls.unsqueeze(-1)).squeeze(-1)
            ones_z = torch.ones_like(n_cam_raw[:, 2:3])
            flip = torch.where(n_cam_raw[:, 2:3] > 0.0, -ones_z, ones_z)
            n_cam_wls = F.normalize(n_cam_raw * flip, p=2, dim=-1, eps=1e-6)

            w_sum_1d = w_sum.squeeze(-1)
            geo_ok = (w_sum_1d / (w_sum_1d + 6.0)) * (det_xy / (det_xy + 5e-5))

        return {
            "n_cam_wls": n_cam_wls,
            "dz_wls": dz_wls,
            "z_c_wls": z_c_wls,
            "w_raw": w_raw,
            "w_sum": w_sum_1d,
            "det_xy": det_xy,
            "s_xx": s_xx,
            "s_yy": s_yy,
            "geo_ok": geo_ok,
        }


class InterInstanceContextBlock(nn.Module):
    """Stack-aware single-layer 4-head inter-instance self-attention with 3D relative position bias."""

    def __init__(self, dim: int = 256, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.wls_proj = nn.Sequential(
            nn.Linear(5, 64),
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
        inst_vec: torch.Tensor,            # (M, 256)
        n_cam_wls: torch.Tensor,           # (M, 3)
        geo_ok: torch.Tensor,              # (M,)
        dz_wls: torch.Tensor,              # (M,)
        p_init: torch.Tensor,              # (M, 3)
        img_idx: Optional[torch.Tensor],   # (M,) or None (single-frame ONNX)
    ) -> torch.Tensor:
        M, D = inst_vec.shape
        wls_summary = torch.cat(
            [n_cam_wls.detach(), geo_ok.detach().unsqueeze(-1), dz_wls.detach().unsqueeze(-1)],
            dim=-1,
        )
        x = inst_vec + self.wls_proj(wls_summary)

        x1 = self.norm1(x)
        qkv = self.qkv(x1).view(M, 3, self.num_heads, self.head_dim)
        q = qkv[:, 0].permute(1, 0, 2)  # (H, M, Dh)
        k = qkv[:, 1].permute(1, 0, 2)  # (H, M, Dh)
        v = qkv[:, 2].permute(1, 0, 2)  # (H, M, Dh)

        dp = (p_init.unsqueeze(1) - p_init.unsqueeze(0)).clamp(-6.0, 6.0)  # (M, M, 3)
        dist = torch.sqrt((dp * dp).sum(dim=-1, keepdim=True) + 1e-6)
        rel_bias = self.rel_pos_mlp(torch.cat([dp, dist], dim=-1)).permute(2, 0, 1)  # (H, M, M)

        attn_logits = torch.bmm(q, k.transpose(1, 2)) * self.scale + rel_bias
        if img_idx is not None:
            same_frame = (img_idx.unsqueeze(1) == img_idx.unsqueeze(0)).to(attn_logits.dtype)
            attn_logits = attn_logits + (1.0 - same_frame).unsqueeze(0) * (-1e4)

        attn = F.softmax(attn_logits, dim=-1)
        attn_v = torch.bmm(attn, v).permute(1, 0, 2).reshape(M, D)

        x = x + self.attn_out(attn_v)
        x = x + self.ffn(self.norm2(x))
        return x


class InstancePlaneHeadV2(nn.Module):
    """DenseFusion + Weighted Least-Squares Solver + Optional Inter-Instance Context Head."""

    def __init__(
        self,
        img_ch: int = 32,
        pt_ch: int = 12,
        include_aux: bool = True,
        use_inter_ctx: bool = True,
    ):
        super().__init__()
        self.use_inter_ctx = bool(use_inter_ctx)

        # Shared v1 architecture submodules (matching M1_best.pt weights directly)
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

        # V2 differentiable WLS + fallback gate + optional inter-instance attention
        self.weight_head = nn.Sequential(
            nn.Conv1d(256, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, 1, 1),
        )
        nn.init.constant_(self.weight_head[-1].bias, 1.0)

        self.wls_solver = DifferentiableWeightedPlaneSolver(ridge_lambda=1e-6)
        self.ctx_block: Optional[InterInstanceContextBlock] = (
            InterInstanceContextBlock(dim=256, num_heads=4) if self.use_inter_ctx else None
        )
        self.gate_head = nn.Sequential(
            nn.Linear(256 + 4, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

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
        }
        if return_aux and self.aux_head is not None:
            out["aux_logits"] = self.aux_head(f_fused)
        return out


class FrustumDenseFusionPlaneNetV2(nn.Module):
    """V2 Plan-2 model combining DenseFusion + Differentiable WLS + Optional Inter-Instance Context."""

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
        self.inst_head = InstancePlaneHeadV2(
            img_ch=img_ch,
            pt_ch=pt_ch,
            include_aux=include_aux,
            use_inter_ctx=use_inter_ctx,
        )

    def forward(self, batch: Dict[str, Any], return_aux: bool = True) -> Dict[str, torch.Tensor]:
        feat_maps = self.img_backbone(batch["images"])
        feat_per_inst = feat_maps[batch["img_idx"]]
        return self.inst_head(
            feat_per_inst,
            batch["pt_feat"],
            batch["pt_uv_grid"],
            batch["pt_valid"],
            batch["roi_grid"],
            batch["roi_mask"],
            batch["R_frustum"],
            batch["r_c"],
            batch["z_init"],
            img_idx=batch["img_idx"],
            return_aux=return_aux,
        )


class InstancePlaneHeadV2OnnxWrapper(nn.Module):
    """Inference-only ONNX export wrapper (aux pruned, single-frame all-instance batch)."""

    def __init__(self, inst_head: InstancePlaneHeadV2):
        super().__init__()
        self.inst_head = inst_head

    def forward(
        self,
        feat_map: torch.Tensor,     # (1, 32, Hf, Wf)
        pt_feat: torch.Tensor,      # (B, N, 12)
        pt_uv_grid: torch.Tensor,   # (B, N, 1, 2)
        pt_valid: torch.Tensor,     # (B, N)
        roi_grid: torch.Tensor,     # (B, 8, 8, 2)
        roi_mask: torch.Tensor,     # (B, 1, 8, 8)
        R_frustum: torch.Tensor,    # (B, 3, 3)
        r_c: torch.Tensor,          # (B, 3)
        z_init: torch.Tensor,       # (B,)
    ):
        feat_b = feat_map.expand(pt_feat.shape[0], -1, -1, -1)
        out = self.inst_head(
            feat_b,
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
        return out["n_cam"], out["z_c"], out["p_c"], out["valid_logit"]


def load_m1_v1_weights(model: FrustumDenseFusionPlaneNetV2, ckpt_path: str) -> Tuple[List[str], List[str]]:
    """Warm-start shared M1 v1 weights from checkpoints/M1_best.pt and verify only expected new keys are missing."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    v1_sd = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(v1_sd, strict=False)
    assert not unexpected, f"Unexpected keys when loading v1 checkpoint: {unexpected}"
    allowed_prefixes = ("inst_head.weight_head.", "inst_head.ctx_block.", "inst_head.gate_head.")
    bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
    assert not bad_missing, f"Shared v1 weights missing during warm-start: {bad_missing}"
    return missing, unexpected


def compute_v2_masked_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    w_normal: float = 10.0,
    w_depth: float = 25.0,
    w_geo: float = 2.0,
    w_valid: float = 0.5,
    w_aux: float = 0.30,
    neg_valid_weight: float = 3.0,
    w_fallback: float = 0.25,
    w_pt_weight: float = 0.20,
) -> Dict[str, torch.Tensor]:
    """V2 masked multi-task loss: primary blended Plan-2 loss + fallback regression + point-weight BCE."""
    base = compute_masked_plan2_loss(
        preds,
        batch,
        w_normal=w_normal,
        w_depth=w_depth,
        w_geo=w_geo,
        w_valid=w_valid,
        w_aux=w_aux,
        neg_valid_weight=neg_valid_weight,
    )
    device = preds["n_cam"].device
    valid_gt = batch["valid_gt"].to(device)
    sup_reg = batch["supervise_reg"].to(device) if "supervise_reg" in batch else (valid_gt > 0.5).float()
    reg_mask = ((valid_gt > 0.5) & (sup_reg > 0.5)).float()
    n_reg = reg_mask.sum().clamp(min=1.0)

    n_gt = batch["n_cam_gt"].to(device)
    z_gt = batch["z_c_gt"].to(device)

    cos_reg = (preds["n_cam_reg"] * n_gt).sum(dim=-1).clamp(-1.0, 1.0)
    l1_reg = torch.abs(preds["n_cam_reg"] - n_gt).mean(dim=-1)
    fb_n = (((1.0 - cos_reg) + 0.5 * l1_reg) * reg_mask).sum() / n_reg
    fb_z = (F.huber_loss(preds["z_c_reg"], z_gt, reduction="none", delta=0.02) * reg_mask).sum() / n_reg
    loss_fb = w_normal * fb_n + w_depth * fb_z

    aux_lbl = batch["aux_lbl"].to(device)
    pt_valid = batch["pt_valid"].to(device)
    w_mask = (pt_valid > 0.5) & (aux_lbl != -100) & (reg_mask.unsqueeze(1) > 0.5)
    loss_pt_w = torch.tensor(0.0, device=device)
    if bool(torch.any(w_mask)):
        w_target = (aux_lbl == 2).float()
        loss_pt_w = F.binary_cross_entropy_with_logits(preds["pt_weight_logit"][w_mask], w_target[w_mask])

    total = base["total"] + w_fallback * loss_fb + w_pt_weight * loss_pt_w
    return {
        "total": total,
        "loss_n": base["loss_n"],
        "loss_z": base["loss_z"],
        "loss_geo": base["loss_geo"],
        "loss_valid": base["loss_valid"],
        "loss_aux": base["loss_aux"],
        "loss_fallback": loss_fb.detach(),
        "loss_pt_weight": loss_pt_w.detach(),
    }
