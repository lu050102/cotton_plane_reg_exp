#!/usr/bin/env python3
"""Train Plan-2 V2 ablation models: M1_v2_wls and M1_v2_wls_ctx on curated real + balanced synth replay."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v2_models import (
    FrustumDenseFusionPlaneNetV2,
    compute_v2_masked_loss,
    load_m1_v1_weights,
)
from src.real_dataset import (
    CuratedBaleDataset,
    MixedRealSynthDataset,
    collate_curated_batch,
    worker_init_fn,
)

TENSOR_KEYS = [
    "images",
    "img_idx",
    "anchor_2d",
    "r_c",
    "R_frustum",
    "z_init",
    "pt_feat",
    "pt_uv_grid",
    "pt_valid",
    "pt_cam_sample",
    "aux_lbl",
    "roi_grid",
    "roi_mask",
    "n_cam_gt",
    "z_c_gt",
    "pc_cam_gt",
    "valid_gt",
    "supervise_reg",
    "supervise_valid",
    "supervise_aux",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = dict(batch)
    for k in TENSOR_KEYS:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)
    return out


def get_max_bn_running_var(model: torch.nn.Module) -> float:
    vals = [
        float(m.running_var.max().item())
        for m in model.modules()
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
    ]
    return max(vals) if vals else 0.0


@torch.no_grad()
def evaluate_val(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    ang_errs: List[float] = []
    depth_errs_mm: List[float] = []
    alphas: List[float] = []
    geo_oks: List[float] = []
    val_probs: List[float] = []
    val_gts: List[int] = []
    losses: List[float] = []

    for batch in val_loader:
        if batch.get("empty", False):
            continue
        batch_dev = move_batch(batch, device)
        preds = model(batch_dev, return_aux=True)
        ld = compute_v2_masked_loss(preds, batch_dev)
        losses.append(float(ld["total"].detach().item()))

        sup_reg = batch_dev["supervise_reg"].cpu().numpy() > 0.5
        sup_val = batch_dev["supervise_valid"].cpu().numpy() > 0.5
        valid_gt = batch_dev["valid_gt"].cpu().numpy()

        n_pred = preds["n_cam"].cpu().numpy()
        n_gt = batch_dev["n_cam_gt"].cpu().numpy()
        z_pred = preds["z_c"].cpu().numpy()
        z_gt = batch_dev["z_c_gt"].cpu().numpy()
        alpha_np = preds["alpha"].cpu().numpy()
        geo_ok_np = preds["geo_ok"].cpu().numpy()
        probs = torch.sigmoid(preds["valid_logit"]).cpu().numpy()

        reg_mask = sup_reg & (valid_gt > 0.5)
        if np.any(reg_mask):
            dots = np.clip(np.sum(n_pred[reg_mask] * n_gt[reg_mask], axis=-1), -1.0, 1.0)
            angs = np.degrees(np.arccos(dots))
            d_mm = np.abs(z_pred[reg_mask] - z_gt[reg_mask]) * 1000.0
            ang_errs.extend(angs.tolist())
            depth_errs_mm.extend(d_mm.tolist())
            alphas.extend(alpha_np[reg_mask].tolist())
            geo_oks.extend(geo_ok_np[reg_mask].tolist())

        if np.any(sup_val):
            val_probs.extend(probs[sup_val].tolist())
            val_gts.extend((valid_gt[sup_val] > 0.5).astype(np.int64).tolist())

    ang_arr = np.asarray(ang_errs, dtype=np.float64)
    dep_arr = np.asarray(depth_errs_mm, dtype=np.float64)
    y_true = np.asarray(val_gts, dtype=np.int64)
    y_prob = np.asarray(val_probs, dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    val_normal_deg = float(np.mean(ang_arr)) if len(ang_arr) else float("nan")
    val_normal_p95_deg = float(np.percentile(ang_arr, 95)) if len(ang_arr) else float("nan")
    val_depth_mm = float(np.mean(dep_arr)) if len(dep_arr) else float("nan")
    val_depth_p95_mm = float(np.percentile(dep_arr, 95)) if len(dep_arr) else float("nan")
    val_valid_f1 = float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else 0.0
    val_valid_auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    tier_a_mask = y_true == 1
    tier_b_mask = y_true == 0
    val_tier_a_pass = float(np.mean(y_pred[tier_a_mask])) if np.any(tier_a_mask) else float("nan")
    val_tier_b_fp = float(np.mean(y_pred[tier_b_mask])) if np.any(tier_b_mask) else float("nan")
    composite = val_normal_deg + 0.1 * val_depth_mm + 5.0 * (1.0 - val_valid_f1)

    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_normal_deg": val_normal_deg,
        "val_normal_p95_deg": val_normal_p95_deg,
        "val_depth_mm": val_depth_mm,
        "val_depth_p95_mm": val_depth_p95_mm,
        "val_valid_f1": val_valid_f1,
        "val_valid_auroc": val_valid_auroc,
        "val_tier_a_pass": val_tier_a_pass,
        "val_tier_b_fp": val_tier_b_fp,
        "mean_alpha": float(np.mean(alphas)) if alphas else 0.0,
        "mean_geo_ok": float(np.mean(geo_oks)) if geo_oks else 0.0,
        "composite": composite,
        "n_reg": int(len(ang_arr)),
        "n_valid_sup": int(len(y_true)),
    }


def train_variant(variant: str, device: torch.device, epochs: int = 40) -> None:
    use_ctx = variant == "wls_ctx"
    model_name = "M1_v2_wls_ctx" if use_ctx else "M1_v2_wls"
    print(f"\n==================== TRAINING {model_name} (use_inter_ctx={use_ctx}) ====================", flush=True)

    set_seed(42)
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints_v2")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, f"{model_name}_best.pt")
    hist_path = os.path.join(ckpt_dir, f"{model_name}_history.json")

    model = FrustumDenseFusionPlaneNetV2(
        img_ch=32,
        pt_ch=12,
        pretrained=False,
        include_aux=True,
        use_inter_ctx=use_ctx,
    ).to(device)
    init_ckpt_path = os.path.join(PROJECT_ROOT, "checkpoints/M1_best.pt")
    missing, unexpected = load_m1_v1_weights(model, init_ckpt_path)
    print(f"Warm-started {model_name} from {init_ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")

    real_train_ds = CuratedBaleDataset(
        os.path.join(PROJECT_ROOT, "data/real_v13_curated"),
        split="train",
        augment=True,
        is_real=True,
        enable_geo_aug=True,
        dark_aug_prob=0.35,
        seed=42,
    )
    synth_train_ds = CuratedBaleDataset(
        os.path.join(PROJECT_ROOT, "data/bale_v13_synth"),
        split="train",
        augment=True,
        is_real=False,
        enable_geo_aug=False,
        dark_aug_prob=0.25,
        seed=142,
    )
    train_ds = MixedRealSynthDataset(
        real_train_ds,
        synth_train_ds,
        real_repeat=2,
        synth_per_epoch=240,
        base_seed=42,
    )
    val_ds = CuratedBaleDataset(
        os.path.join(PROJECT_ROOT, "data/real_v13_curated"),
        split="val",
        augment=False,
        is_real=True,
        enable_geo_aug=False,
        seed=42,
    )
    synth_val_ds = CuratedBaleDataset(
        os.path.join(PROJECT_ROOT, "data/bale_v13_synth"),
        split="val",
        augment=False,
        is_real=False,
        enable_geo_aug=False,
        seed=142,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_curated_batch,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_curated_batch,
        pin_memory=True,
    )
    synth_val_loader = DataLoader(
        synth_val_ds,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_curated_batch,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.img_backbone.parameters(), "lr": 1e-4},
            {"params": model.inst_head.parameters(), "lr": 3e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history: List[Dict[str, Any]] = []
    ep0_val = evaluate_val(model, val_loader, device)
    ep0_syn = evaluate_val(model, synth_val_loader, device)
    ep0_bn = get_max_bn_running_var(model)
    print(
        f"[{model_name} Ep00] real_val: n_deg={ep0_val['val_normal_deg']:.2f} z_mm={ep0_val['val_depth_mm']:.1f} "
        f"f1={ep0_val['val_valid_f1']:.4f} auroc={ep0_val['val_valid_auroc']:.4f} alpha={ep0_val['mean_alpha']:.3f} comp={ep0_val['composite']:.3f} | "
        f"syn_n={ep0_syn['val_normal_deg']:.2f} syn_alpha={ep0_syn['mean_alpha']:.3f} | bn_var={ep0_bn:.1f}",
        flush=True,
    )
    history.append({"epoch": 0, "train": None, "val": ep0_val, "synth_val": ep0_syn, "max_bn_running_var": ep0_bn})

    best_composite = float("inf")
    best_epoch = -1
    fallback_composite = float("inf")
    fallback_payload: Dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(ep)
        model.train()

        ep_losses = {
            "total": [], "loss_n": [], "loss_z": [], "loss_geo": [],
            "loss_valid": [], "loss_aux": [], "loss_fallback": [], "loss_pt_weight": [],
        }
        for batch in train_loader:
            if batch.get("empty", False):
                continue
            batch_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_dev, return_aux=True)
            ld = compute_v2_masked_loss(preds, batch_dev)
            assert torch.isfinite(ld["total"]), f"Non-finite loss in {model_name} ep={ep}"
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            ep_losses["total"].append(float(ld["total"].detach().item()))
            for k in ("loss_n", "loss_z", "loss_geo", "loss_valid", "loss_aux", "loss_fallback", "loss_pt_weight"):
                ep_losses[k].append(float(ld[k].item()))

        max_bn_var = get_max_bn_running_var(model)
        assert max_bn_var < 500.0, f"BatchNorm running_var exploded in {model_name} ep={ep}: {max_bn_var}"

        scheduler.step()
        train_summary = {k: float(np.mean(v)) if v else float("nan") for k, v in ep_losses.items()}
        val_metrics = evaluate_val(model, val_loader, device)
        synth_metrics = evaluate_val(model, synth_val_loader, device)
        dt = time.time() - t0

        lr_bb = float(optimizer.param_groups[0]["lr"])
        lr_hd = float(optimizer.param_groups[1]["lr"])

        if val_metrics["composite"] < fallback_composite:
            fallback_composite = val_metrics["composite"]
            fallback_payload = {
                "model": model_name,
                "variant": variant,
                "use_inter_ctx": use_ctx,
                "epoch": ep,
                "state_dict": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}),
                "val_metrics": val_metrics,
                "synth_val_metrics": synth_metrics,
                "max_bn_running_var": max_bn_var,
            }

        synth_ok = synth_metrics["val_normal_deg"] <= 4.5
        is_best = synth_ok and (val_metrics["composite"] < best_composite)
        if is_best:
            best_composite = val_metrics["composite"]
            best_epoch = ep
            torch.save(
                {
                    "model": model_name,
                    "variant": variant,
                    "use_inter_ctx": use_ctx,
                    "epoch": ep,
                    "state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "synth_val_metrics": synth_metrics,
                    "max_bn_running_var": max_bn_var,
                },
                best_ckpt_path,
            )

        print(
            f"[{model_name} Ep {ep:02d}/{epochs:02d}] ({dt:.1f}s) "
            f"tr={train_summary['total']:.3f}(n={train_summary['loss_n']:.4f},pw={train_summary['loss_pt_weight']:.3f}) | "
            f"val n={val_metrics['val_normal_deg']:.2f}(p95={val_metrics['val_normal_p95_deg']:.2f}) "
            f"z={val_metrics['val_depth_mm']:.1f} f1={val_metrics['val_valid_f1']:.4f} "
            f"auc={val_metrics['val_valid_auroc']:.4f} alp={val_metrics['mean_alpha']:.2f} comp={val_metrics['composite']:.2f} | "
            f"syn_n={synth_metrics['val_normal_deg']:.2f}(alp={synth_metrics['mean_alpha']:.2f}) bn={max_bn_var:.1f}"
            + (" *BEST*" if is_best else (" [syn>4.5]" if not synth_ok else "")),
            flush=True,
        )
        history.append(
            {
                "epoch": ep,
                "elapsed_s": dt,
                "lr_backbone": lr_bb,
                "lr_head": lr_hd,
                "train": train_summary,
                "val": val_metrics,
                "synth_val": synth_metrics,
                "max_bn_running_var": max_bn_var,
                "is_best": is_best,
            }
        )
        with open(hist_path, "w") as f:
            json.dump({"model": model_name, "best_epoch": best_epoch, "best_composite": best_composite, "history": history}, f, indent=2)

    if best_epoch == -1 and fallback_payload:
        best_epoch = fallback_payload["epoch"]
        best_composite = fallback_composite
        torch.save(fallback_payload, best_ckpt_path)
        print(f"WARNING: No epoch met synth_val_normal_deg<=4.5; saved fallback ep={best_epoch} comp={best_composite:.4f}")
    else:
        print(f"Finished {model_name}: best_epoch={best_epoch}, best_composite={best_composite:.4f}, saved to {best_ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["wls", "wls_ctx"], choices=["wls", "wls_ctx"])
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required"

    for v in args.variants:
        train_variant(v, device, epochs=args.epochs)


if __name__ == "__main__":
    main()
