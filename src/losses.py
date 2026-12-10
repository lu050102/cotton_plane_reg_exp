"""Multi-task training losses for Plan-2 instance plane regression."""

from typing import Dict
import torch
import torch.nn.functional as F


def compute_plan2_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict,
    w_normal: float = 10.0,
    w_depth: float = 25.0,
    w_geo: float = 2.0,
    w_valid: float = 0.5,
    w_aux: float = 0.30,
) -> Dict[str, torch.Tensor]:
    """Compute masked multi-task loss (normal cosine+L1 + anchor depth Huber + body plane geo + valid BCE + aux)."""
    device = preds["n_cam"].device
    valid_gt = batch["valid_gt"].to(device)
    valid_mask = (valid_gt > 0.5).float()
    n_valid = valid_mask.sum().clamp(min=1.0)

    n_gt = batch["n_cam_gt"].to(device)
    z_gt = batch["z_c_gt"].to(device)

    # 1. Cosine + L1 normal error (keeps crisp gradients below 3 deg)
    cos_sim = (preds["n_cam"] * n_gt).sum(dim=-1).clamp(-1.0, 1.0)
    l1_n = torch.abs(preds["n_cam"] - n_gt).mean(dim=-1)
    loss_n = (((1.0 - cos_sim) + 0.5 * l1_n) * valid_mask).sum() / n_valid

    # 2. Anchor depth Huber error (meters)
    loss_z = (F.huber_loss(preds["z_c"], z_gt, reduction="none", delta=0.02) * valid_mask).sum() / n_valid

    # 3. PlaneRCNN-inspired point-to-plane consistency on body points (label==1 -> aux_lbl==2)
    pts_cam = batch["pt_cam_sample"].to(device)
    aux_lbl = batch["aux_lbl"].to(device)
    pt_valid = batch["pt_valid"].to(device)
    body_mask = ((aux_lbl == 2) & (pt_valid > 0.5)).float()
    body_cnt = body_mask.sum(dim=1)
    has_body = (body_cnt > 0).float() * valid_mask

    p_c = preds["p_c"].unsqueeze(1)
    n_p = preds["n_cam"].unsqueeze(1)
    pt_dist = torch.abs(((pts_cam - p_c) * n_p).sum(dim=-1))
    inst_geo = (pt_dist * body_mask).sum(dim=1) / body_cnt.clamp(min=1.0)
    loss_geo = (inst_geo * has_body).sum() / has_body.sum().clamp(min=1.0)

    # 4. Class-balanced validity BCE
    bce_raw = F.binary_cross_entropy_with_logits(preds["valid_logit"], valid_gt, reduction="none")
    bce_weight = torch.where(valid_gt < 0.5, 4.0, 1.0)
    loss_valid = (bce_raw * bce_weight).mean()

    total = w_normal * loss_n + w_depth * loss_z + w_geo * loss_geo + w_valid * loss_valid

    loss_aux = torch.tensor(0.0, device=device)
    if w_aux > 0.0 and "aux_logits" in preds:
        loss_aux = F.cross_entropy(preds["aux_logits"], aux_lbl, ignore_index=-100)
        total = total + w_aux * loss_aux

    return {
        "total": total,
        "loss_n": loss_n.detach(),
        "loss_z": loss_z.detach(),
        "loss_geo": loss_geo.detach(),
        "loss_valid": loss_valid.detach(),
        "loss_aux": loss_aux.detach(),
    }
