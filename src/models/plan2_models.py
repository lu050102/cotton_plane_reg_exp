"""Plan-2 Instance Plane Direct Regression models & TensorRT-friendly ONNX export wrapper.

Upgraded V2 Architecture:
  - Shared PointGeomEncoder (12-ch 2nd-order local coords + 1x1 Conv + MaskedSelfAttention(128, 4h)
    + PointNet global-to-local propagation) used identically by M3 and M1.
  - Dual Pooling (GatedAttentionPool + MaskedMaxPool) for sharp plane-slope + outlier suppression.
  - Lighter 2D ImageBackboneLite (ResNet18 truncated at layer2 -> 32-ch FPN, ~0.7M params) + Dropout(0.2)
    on global RoI features to eliminate 2D overfitting and reduce AGX Orin latency.
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def masked_max_pool(feat: torch.Tensor, pt_valid: torch.Tensor) -> torch.Tensor:
    """Masked max pooling over N points (TRT-10 native ReduceMax, safe when pt_valid is all-zero)."""
    has_pts = (pt_valid.sum(dim=-1, keepdim=True) > 0.5).to(feat.dtype)
    masked = feat + (1.0 - pt_valid.unsqueeze(1)) * (-1e4)
    return masked.max(dim=-1).values * has_pts


class GatedAttentionPool(nn.Module):
    """Masked gated attention pooling over N points (1x1 Conv + Masked Softmax + Sum)."""

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(dim, dim // 2, 1, bias=False),
            nn.BatchNorm1d(dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv1d(dim // 2, 1, 1),
        )

    def forward(self, feat: torch.Tensor, pt_valid: torch.Tensor) -> torch.Tensor:
        has_pts = (pt_valid.sum(dim=-1, keepdim=True) > 0.5).to(feat.dtype)
        logits = self.attn(feat).squeeze(1)
        logits = logits + (1.0 - pt_valid) * (-1e4)
        weights = F.softmax(logits, dim=-1).unsqueeze(1)
        return torch.sum(feat * weights, dim=-1) * has_pts


class MaskedSelfAttention(nn.Module):
    """Lightweight single-instance Multi-Head Self-Attention (100% native ONNX opset-17 MatMul+Softmax)."""

    def __init__(self, dim: int = 128, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Conv1d(dim, dim * 3, 1, bias=False)
        self.proj = nn.Sequential(
            nn.Conv1d(dim, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
        )
        self.ffn = nn.Sequential(
            nn.Conv1d(dim, dim * 2, 1, bias=False),
            nn.BatchNorm1d(dim * 2),
            nn.SiLU(inplace=True),
            nn.Conv1d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
        )

    def forward(self, x: torch.Tensor, pt_valid: torch.Tensor) -> torch.Tensor:
        # x: (B, D, N), pt_valid: (B, N)
        B, D, N = x.shape
        qkv = self.qkv(x).view(B, 3, self.num_heads, self.head_dim, N)
        q = qkv[:, 0].permute(0, 1, 3, 2)  # (B, H, N, Dh)
        k = qkv[:, 1].permute(0, 1, 3, 2)  # (B, H, N, Dh)
        v = qkv[:, 2].permute(0, 1, 3, 2)  # (B, H, N, Dh)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        key_mask = (1.0 - pt_valid).unsqueeze(1).unsqueeze(2) * (-1e4)
        attn = F.softmax(attn + key_mask, dim=-1)
        out = torch.matmul(attn, v).permute(0, 1, 3, 2).reshape(B, D, N)

        x = F.silu(x + self.proj(out))
        x = F.silu(x + self.ffn(x))
        return x * pt_valid.unsqueeze(1)


class PointGeomEncoder(nn.Module):
    """Shared 3D encoder: 12-ch MLP + MaskedSelfAttention + global-to-local PointNet propagation."""

    def __init__(self, pt_ch: int = 12, feat_dim: int = 128):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(pt_ch, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, feat_dim, 1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.SiLU(inplace=True),
        )
        self.sa = MaskedSelfAttention(dim=feat_dim, num_heads=4)
        self.g2l = nn.Sequential(
            nn.Conv1d(feat_dim * 2, feat_dim, 1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, pt_feat: torch.Tensor, pt_valid: torch.Tensor) -> torch.Tensor:
        x = self.mlp1(pt_feat.transpose(1, 2)) * pt_valid.unsqueeze(1)  # (B, 128, N)
        x = self.sa(x, pt_valid)
        g = masked_max_pool(x, pt_valid).unsqueeze(-1).expand(-1, -1, x.shape[-1])
        out = self.g2l(torch.cat([x, g], dim=1))
        return out * pt_valid.unsqueeze(1)


class DecoupledPlaneHead(nn.Module):
    """Decoupled FP32 regression heads for (unit normal n_cam, residual anchor depth Z_c, valid_logit)."""

    def __init__(self, in_dim: int = 256):
        super().__init__()
        self.normal_head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 3),
        )
        nn.init.constant_(self.normal_head[-1].bias, 0.0)
        self.normal_head[-1].bias.data[2] = -2.0

        self.depth_head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.depth_head[-1].weight)
        nn.init.zeros_(self.depth_head[-1].bias)

        self.valid_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        inst_feat: torch.Tensor,
        R_frustum: torch.Tensor,
        r_c: torch.Tensor,
        z_init: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            f32 = inst_feat.float()
            R32 = R_frustum.float()
            rc32 = r_c.float()
            zi32 = z_init.float()

            n_local_raw = self.normal_head(f32)
            n_local = F.normalize(n_local_raw, p=2, dim=-1, eps=1e-6)
            n_cam_raw = torch.bmm(R32.transpose(1, 2), n_local.unsqueeze(-1)).squeeze(-1)
            ones = torch.ones_like(n_cam_raw[:, 2:3])
            flip = torch.where(n_cam_raw[:, 2:3] > 0.0, -ones, ones)
            n_cam = n_cam_raw * flip

            dz = self.depth_head(f32).squeeze(-1)
            z_c = (zi32 + dz).clamp(min=0.35, max=12.0)
            p_c = z_c.unsqueeze(-1) * rc32

            valid_logit = self.valid_head(f32).squeeze(-1)
        return {
            "n_cam": n_cam,
            "z_c": z_c,
            "p_c": p_c,
            "valid_logit": valid_logit,
        }


class FrustumPointNetPlane(nn.Module):
    """M3: Upgraded 3D-only Frustum PointNet + Self-Attention baseline."""

    def __init__(self, pt_ch: int = 12):
        super().__init__()
        self.pt_enc = PointGeomEncoder(pt_ch=pt_ch, feat_dim=128)
        self.post = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        self.attn_pool = GatedAttentionPool(256)
        self.fuse = nn.Sequential(
            nn.Linear(512 + 3, 256),
            nn.SiLU(inplace=True),
        )
        self.head = DecoupledPlaneHead(256)

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        pt_valid = batch["pt_valid"]
        f_3d = self.post(self.pt_enc(batch["pt_feat"], pt_valid))
        g_attn = self.attn_pool(f_3d, pt_valid)
        g_max = masked_max_pool(f_3d, pt_valid)
        inst_feat = self.fuse(torch.cat([g_attn, g_max, batch["r_c"]], dim=-1))
        return self.head(inst_feat, batch["R_frustum"], batch["r_c"], batch["z_init"])


class RGBXYZDRoIPlane(nn.Module):
    """M2: 2D-only projected RGB + XYZD ROI CNN baseline."""

    def __init__(self, in_ch: int = 7, pretrained: bool = True):
        super().__init__()
        try:
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)
        except Exception:
            backbone = resnet18(weights=None)

        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv1.weight[:, :3] = old_conv1.weight
            nn.init.kaiming_normal_(new_conv1.weight[:, 3:], mode="fan_out", nonlinearity="relu")
            new_conv1.weight[:, 3:] *= 0.25
        backbone.conv1 = new_conv1

        self.img_backbone = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3,
        )
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.20),
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Linear(256 + 3, 256),
            nn.SiLU(inplace=True),
        )
        self.head = DecoupledPlaneHead(256)

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        f = self.proj(self.img_backbone(batch["roi_7ch"]))
        inst_feat = self.fuse(torch.cat([f, batch["r_c"]], dim=-1))
        return self.head(inst_feat, batch["R_frustum"], batch["r_c"], batch["z_init"])


class ImageBackboneLite(nn.Module):
    """Truncated ResNet18 (layer1+layer2 only, ~0.7M params) FPN producing 32-ch dense feature map at stride 4."""

    def __init__(self, out_ch: int = 32, pretrained: bool = True):
        super().__init__()
        try:
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)
        except Exception:
            backbone = resnet18(weights=None)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)  # /4
        self.layer1 = backbone.layer1  # 64, /4
        self.layer2 = backbone.layer2  # 128, /8

        self.lat1 = nn.Conv2d(64, out_ch, 1)
        self.lat2 = nn.Conv2d(128, out_ch, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        p2 = self.lat2(c2)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(p1)  # (B_img, 32, H/4, W/4)


class InstancePlaneHead(nn.Module):
    """Instance-level pixel-point DenseFusion + DualPooling head."""

    def __init__(self, img_ch: int = 32, pt_ch: int = 12, include_aux: bool = True):
        super().__init__()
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
        out = self.plane_head(inst_vec, R_frustum, r_c, z_init)

        if return_aux and self.aux_head is not None:
            out["aux_logits"] = self.aux_head(f_fused)
        return out


class FrustumDenseFusionPlaneNet(nn.Module):
    """M1: Upgraded Plan-2 main model."""

    def __init__(self, img_ch: int = 32, pt_ch: int = 12, pretrained: bool = True, include_aux: bool = True):
        super().__init__()
        self.img_backbone = ImageBackboneLite(out_ch=img_ch, pretrained=pretrained)
        self.inst_head = InstancePlaneHead(img_ch=img_ch, pt_ch=pt_ch, include_aux=include_aux)

    def forward(self, batch: Dict, return_aux: bool = True) -> Dict[str, torch.Tensor]:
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
            return_aux=return_aux,
        )


class InstancePlaneHeadOnnxWrapper(nn.Module):
    """Inference-only ONNX export wrapper (aux pruned)."""

    def __init__(self, inst_head: InstancePlaneHead):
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
            feat_b, pt_feat, pt_uv_grid, pt_valid, roi_grid, roi_mask,
            R_frustum, r_c, z_init, return_aux=False
        )
        return out["n_cam"], out["z_c"], out["p_c"], out["valid_logit"]
