"""Pure-real controlled A/B training on 500-frame vendor batch 1 (raw vs recentered).

No synthetic pretraining weights (ImageNet ResNet18 only), no synthetic replay,
no mixing with real_v13_curated. Identical hyperparameters, seed, and 339/60/101
episode-isolated splits across both variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v2_models import (
    FrustumDenseFusionPlaneNetV2,
    compute_v2_masked_loss,
)
from src.real_dataset import (
    CuratedBaleDataset,
    collate_curated_batch,
    worker_init_fn,
)

TENSOR_KEYS = [
    "images", "img_idx", "anchor_2d", "r_c", "R_frustum", "z_init",
    "pt_feat", "pt_uv_grid", "pt_valid", "pt_cam_sample", "aux_lbl",
    "roi_grid", "roi_mask", "n_cam_gt", "z_c_gt", "pc_cam_gt",
    "valid_gt", "supervise_reg", "supervise_valid", "supervise_aux",
]


def set_seed(seed: int) -> None:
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
    mx = 0.0
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            if m.running_var is not None:
                v = float(m.running_var.detach().max().item())
                if v > mx:
                    mx = v
    return mx


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def evaluate_val(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    losses = []
    ang_errs = []
    depth_errs_mm = []
    depth_signed_mm = []
    alphas = []
    geo_oks = []

    for batch in loader:
        if batch.get("empty", False):
            continue
        batch_dev = move_batch(batch, device)
        preds = model(batch_dev, return_aux=True)
        ld = compute_v2_masked_loss(preds, batch_dev)
        losses.append(float(ld["total"].detach().item()))

        sup_reg = batch_dev["supervise_reg"].cpu().numpy() > 0.5
        valid_gt = batch_dev["valid_gt"].cpu().numpy()
        reg_mask = sup_reg & (valid_gt > 0.5)
        if np.any(reg_mask):
            n_pred = preds["n_cam"].cpu().numpy()[reg_mask]
            n_gt = batch_dev["n_cam_gt"].cpu().numpy()[reg_mask]
            z_pred = preds["z_c"].cpu().numpy()[reg_mask]
            z_gt = batch_dev["z_c_gt"].cpu().numpy()[reg_mask]
            dots = np.clip(np.sum(n_pred * n_gt, axis=-1), -1.0, 1.0)
            angs = np.degrees(np.arccos(dots))
            diff_mm = (z_pred - z_gt) * 1000.0
            ang_errs.extend(angs.tolist())
            depth_errs_mm.extend(np.abs(diff_mm).tolist())
            depth_signed_mm.extend(diff_mm.tolist())
            alphas.extend(preds["alpha"].cpu().numpy()[reg_mask].tolist())
            geo_oks.extend(preds["geo_ok"].cpu().numpy()[reg_mask].tolist())

    ang_arr = np.asarray(ang_errs, dtype=np.float64)
    dep_arr = np.asarray(depth_errs_mm, dtype=np.float64)
    ds_arr = np.asarray(depth_signed_mm, dtype=np.float64)
    val_normal_deg = float(np.mean(ang_arr)) if len(ang_arr) else float("nan")
    val_normal_p50 = float(np.percentile(ang_arr, 50)) if len(ang_arr) else float("nan")
    val_normal_p95 = float(np.percentile(ang_arr, 95)) if len(ang_arr) else float("nan")
    val_depth_mm = float(np.mean(dep_arr)) if len(dep_arr) else float("nan")
    val_depth_p50 = float(np.percentile(dep_arr, 50)) if len(dep_arr) else float("nan")
    val_depth_p95 = float(np.percentile(dep_arr, 95)) if len(dep_arr) else float("nan")
    val_depth_bias = float(np.mean(ds_arr)) if len(ds_arr) else float("nan")
    geo_score = val_normal_deg + 0.1 * val_depth_mm

    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "val_normal_deg": val_normal_deg,
        "val_normal_p50_deg": val_normal_p50,
        "val_normal_p95_deg": val_normal_p95,
        "val_depth_mm": val_depth_mm,
        "val_depth_p50_mm": val_depth_p50,
        "val_depth_p95_mm": val_depth_p95,
        "val_depth_bias_mm": val_depth_bias,
        "mean_alpha": float(np.mean(alphas)) if alphas else 0.0,
        "mean_geo_ok": float(np.mean(geo_oks)) if geo_oks else 0.0,
        "geo_score": geo_score,
        "n_reg": int(len(ang_arr)),
    }


def train_one(
    tag: str,
    data_dir: str,
    out_dir: str,
    use_ctx: bool,
    epochs: int,
    batch_size: int,
    lr_bb: float,
    lr_head: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    model_name = f"M1_v2_{'wls_ctx' if use_ctx else 'wls'}_{tag}"
    best_ckpt = os.path.join(out_dir, f"{model_name}_best.pt")
    hist_path = os.path.join(out_dir, f"{model_name}_history.json")

    print(f"\n==================== TRAINING {model_name} (pure real: {data_dir}) ====================", flush=True)
    model = FrustumDenseFusionPlaneNetV2(
        img_ch=32,
        pt_ch=12,
        pretrained=True,
        include_aux=True,
        use_inter_ctx=use_ctx,
    ).to(device)
    init_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_ds = CuratedBaleDataset(
        data_dir,
        split="train",
        augment=True,
        is_real=True,
        enable_geo_aug=True,
        dark_aug_prob=0.35,
        seed=seed,
    )
    val_ds = CuratedBaleDataset(
        data_dir,
        split="val",
        augment=False,
        is_real=True,
        enable_geo_aug=False,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_curated_batch,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_curated_batch,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.img_backbone.parameters(), "lr": lr_bb},
            {"params": model.inst_head.parameters(), "lr": lr_head},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    print(f"Params: {n_params:,} | train_frames={len(train_ds)} | val_frames={len(val_ds)} | git={git_hash}", flush=True)

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_epoch = -1
    total_opt_steps = 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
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
            total_opt_steps += 1

            ep_losses["total"].append(float(ld["total"].detach().item()))
            for k in ("loss_n", "loss_z", "loss_geo", "loss_valid", "loss_aux", "loss_fallback", "loss_pt_weight"):
                ep_losses[k].append(float(ld[k].item()))

        max_bn_var = get_max_bn_running_var(model)
        assert max_bn_var < 500.0, f"BN var exploded in {model_name} ep={ep}: {max_bn_var}"
        scheduler.step()

        tr_sum = {k: float(np.mean(v)) if v else float("nan") for k, v in ep_losses.items()}
        val_m = evaluate_val(model, val_loader, device)
        dt = time.time() - t0

        is_best = val_m["geo_score"] < best_score
        if is_best:
            best_score = val_m["geo_score"]
            best_epoch = ep
            torch.save(
                {
                    "model": model_name,
                    "tag": tag,
                    "data_dir": data_dir,
                    "use_inter_ctx": use_ctx,
                    "init_source": "torchvision_resnet18_imagenet_only",
                    "epoch": ep,
                    "total_opt_steps": total_opt_steps,
                    "git_hash": git_hash,
                    "state_dict": model.state_dict(),
                    "val_metrics": val_m,
                    "max_bn_running_var": max_bn_var,
                },
                best_ckpt,
            )

        if ep == 1 or ep % 5 == 0 or ep == epochs or is_best:
            print(
                f"[{model_name} Ep {ep:02d}/{epochs:02d}] ({dt:.1f}s) "
                f"tr={tr_sum['total']:.3f}(n={tr_sum['loss_n']:.4f},z={tr_sum['loss_z']:.3f},geo={tr_sum['loss_geo']:.3f},pw={tr_sum['loss_pt_weight']:.3f}) | "
                f"val n={val_m['val_normal_deg']:.2f}(p50={val_m['val_normal_p50_deg']:.2f},p95={val_m['val_normal_p95_deg']:.2f}) "
                f"z={val_m['val_depth_mm']:.1f}mm(bias={val_m['val_depth_bias_mm']:+.1f}) "
                f"alp={val_m['mean_alpha']:.2f} sc={val_m['geo_score']:.2f} bn={max_bn_var:.1f}"
                + (" *BEST*" if is_best else ""),
                flush=True,
            )
        history.append({
            "epoch": ep,
            "elapsed_s": round(dt, 2),
            "opt_steps_cum": total_opt_steps,
            "train": tr_sum,
            "val": val_m,
            "max_bn_running_var": max_bn_var,
            "is_best": is_best,
        })

    final_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    param_l2_delta = float(torch.norm(final_param_vec - init_param_vec).item())
    ckpt_sha = file_sha256(best_ckpt)
    ckpt_mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(best_ckpt)))

    summary = {
        "model": model_name,
        "tag": tag,
        "data_dir": data_dir,
        "use_inter_ctx": use_ctx,
        "init_source": "torchvision_resnet18_imagenet_only (no synthetic pretrain, no synthetic replay)",
        "git_hash": git_hash,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_backbone": lr_bb,
        "lr_head": lr_head,
        "total_opt_steps": total_opt_steps,
        "param_l2_delta": param_l2_delta,
        "best_epoch": best_epoch,
        "best_geo_score": best_score,
        "best_ckpt_abs_path": os.path.abspath(best_ckpt),
        "best_ckpt_mtime": ckpt_mtime,
        "best_ckpt_sha256": ckpt_sha,
        "history": history,
    }
    with open(hist_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"FINISHED {model_name}: best_ep={best_epoch}, best_score={best_score:.3f}, opt_steps={total_opt_steps}, param_delta={param_l2_delta:.3f}, sha256={ckpt_sha[:16]}...", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr-bb", type=float, default=2e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ctx", action="store_true")
    parser.add_argument("--only", choices=["all", "raw", "recentered"], default="all")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(PROJECT_ROOT, "checkpoints_vendor500_pure_real")
    runs = []
    if args.only in ("all", "raw"):
        runs.append(("vendor500_raw", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_raw")))
    if args.only in ("all", "recentered"):
        runs.append(("vendor500_recentered", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered")))

    for tag, ddir in runs:
        train_one(
            tag=tag,
            data_dir=ddir,
            out_dir=out_dir,
            use_ctx=args.use_ctx,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_bb=args.lr_bb,
            lr_head=args.lr_head,
            seed=args.seed,
            device=device,
        )


if __name__ == "__main__":
    main()
