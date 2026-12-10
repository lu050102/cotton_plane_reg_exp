#!/usr/bin/env python3
"""Train Plan-2 models (M3, M2, M1_no_aux, M1) on v1.3 cotton bale dataset."""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.dataset import BaleFrameDataset, collate_frame_batch
from src.losses import compute_plan2_loss
from src.models.plan2_models import (
    FrustumDenseFusionPlaneNet,
    FrustumPointNetPlane,
    RGBXYZDRoIPlane,
)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    tensor_keys = [
        "images", "img_idx", "pt_feat", "pt_uv_grid", "pt_valid",
        "pt_cam_sample", "roi_grid", "roi_mask", "roi_7ch",
        "R_frustum", "r_c", "z_init", "n_cam_gt", "z_c_gt", "valid_gt", "aux_lbl",
    ]
    out = dict(batch)
    for k in tensor_keys:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)
    return out


def build_model(name: str, pretrained: bool = True) -> torch.nn.Module:
    if name == "M3":
        return FrustumPointNetPlane(pt_ch=12)
    if name == "M2":
        return RGBXYZDRoIPlane(in_ch=7, pretrained=pretrained)
    if name == "M1_no_aux":
        return FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=pretrained, include_aux=False)
    if name == "M1":
        return FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=pretrained, include_aux=True)
    raise ValueError(f"Unknown model name: {name}")


@torch.no_grad()
def evaluate_split(model: torch.nn.Module, loader: DataLoader, device: torch.device, w_aux: float) -> Dict:
    model.eval()
    ang_errs = []
    z_errs_mm = []
    val_probs = []
    val_gts = []
    loss_sum = 0.0
    n_batches = 0

    for raw_batch in loader:
        if raw_batch.get("empty", False):
            continue
        batch = move_batch_to_device(raw_batch, device)
        preds = model(batch)
        loss_d = compute_plan2_loss(preds, batch, w_aux=w_aux)
        loss_sum += float(loss_d["total"].item())
        n_batches += 1

        vg = batch["valid_gt"].cpu().numpy()
        vp = torch.sigmoid(preds["valid_logit"]).cpu().numpy()
        val_probs.append(vp)
        val_gts.append(vg)

        m_v = vg > 0.5
        if np.any(m_v):
            n_p = preds["n_cam"].cpu().numpy()[m_v]
            n_g = batch["n_cam_gt"].cpu().numpy()[m_v]
            dots = np.clip(np.sum(n_p * n_g, axis=-1), -1.0, 1.0)
            angs = np.degrees(np.arccos(dots))
            ang_errs.append(angs)

            zp = preds["z_c"].cpu().numpy()[m_v]
            zg = batch["z_c_gt"].cpu().numpy()[m_v]
            z_errs_mm.append(np.abs(zp - zg) * 1000.0)

    ang_all = np.concatenate(ang_errs) if ang_errs else np.array([90.0])
    z_all = np.concatenate(z_errs_mm) if z_errs_mm else np.array([1000.0])
    vp_all = np.concatenate(val_probs)
    vg_all = np.concatenate(val_gts)

    mean_ang = float(np.mean(ang_all))
    mae_mm = float(np.mean(z_all))
    f1 = float(f1_score(vg_all, (vp_all >= 0.5).astype(np.int32), zero_division=0))
    auroc = float(roc_auc_score(vg_all, vp_all)) if len(np.unique(vg_all)) > 1 else 1.0
    composite = mean_ang + 0.1 * mae_mm  # val_normal_deg + 100 * val_depth_m

    return {
        "val_loss": loss_sum / max(1, n_batches),
        "val_normal_deg": mean_ang,
        "val_normal_p95_deg": float(np.percentile(ang_all, 95)),
        "val_depth_mm": mae_mm,
        "val_depth_p95_mm": float(np.percentile(z_all, 95)),
        "val_valid_f1": f1,
        "val_valid_auroc": auroc,
        "composite": composite,
    }


def train_one(name: str, data_dir: str, epochs: int, batch_size: int, lr: float, seed: int) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = BaleFrameDataset(data_dir, split="train", augment=True, seed=seed)
    val_ds = BaleFrameDataset(data_dir, split="val", augment=False, seed=seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
        pin_memory=True, collate_fn=collate_frame_batch,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=4,
        pin_memory=True, collate_fn=collate_frame_batch,
    )

    model = build_model(name, pretrained=True).to(device)
    w_aux = 0.30 if name == "M1" else 0.0
    if hasattr(model, "img_backbone"):
        bb_params = list(model.img_backbone.parameters())
        bb_ids = {id(p) for p in bb_params}
        head_params = [p for p in model.parameters() if id(p) not in bb_ids]
        optimizer = torch.optim.AdamW(
            [{"params": bb_params, "lr": 2e-4}, {"params": head_params, "lr": lr}],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_score = float("inf")
    history: List[Dict] = []
    ckpt_path = os.path.join(ROOT, "checkpoints", f"{name}_best.pt")
    hist_path = os.path.join(ROOT, "checkpoints", f"{name}_history.json")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {name} (params={n_params:,}, w_aux={w_aux}, epochs={epochs}) ===")
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n, tr_z, tr_steps = 0.0, 0.0, 0.0, 0
        for raw_batch in train_loader:
            if raw_batch.get("empty", False):
                continue
            batch = move_batch_to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch)
            loss_d = compute_plan2_loss(preds, batch, w_aux=w_aux)
            loss = loss_d["total"]
            assert torch.isfinite(loss), f"Non-finite loss in {name} epoch {ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            tr_loss += float(loss.item())
            tr_n += float(loss_d["loss_n"].item())
            tr_z += float(loss_d["loss_z"].item())
            tr_steps += 1

        scheduler.step()
        val_m = evaluate_split(model, val_loader, device, w_aux=w_aux)
        row = {
            "epoch": ep,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": tr_loss / max(1, tr_steps),
            "train_loss_n": tr_n / max(1, tr_steps),
            "train_loss_z": tr_z / max(1, tr_steps),
            **val_m,
        }
        history.append(row)

        if val_m["composite"] < best_score:
            best_score = val_m["composite"]
            torch.save({"model": name, "epoch": ep, "state_dict": model.state_dict(), "val_metrics": val_m}, ckpt_path)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[{name}] ep {ep:02d}/{epochs} | tr_loss={row['train_loss']:.4f} | "
                f"val_ang={val_m['val_normal_deg']:.2f}° (P95={val_m['val_normal_p95_deg']:.2f}°) | "
                f"val_z={val_m['val_depth_mm']:.1f}mm (P95={val_m['val_depth_p95_mm']:.1f}mm) | "
                f"valid_F1={val_m['val_valid_f1']:.3f} | best={best_score:.2f}"
            )

    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Finished {name} in {time.time() - t_start:.1f}s -> best_score={best_score:.3f} saved to {ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data/bale_v13_synth"))
    parser.add_argument("--models", nargs="+", default=["M3", "M2", "M1_no_aux", "M1"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for m in args.models:
        train_one(m, args.data_dir, args.epochs, args.batch_size, args.lr, args.seed)


if __name__ == "__main__":
    main()
