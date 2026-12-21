"""Train M1_v3_irls_ctx on 100% real data (strictly 7 train episodes, zero test leakage).

Training data:
  - vendor_batch1_500_recentered/train (339 frames, 7 eps), excluding training-only noisy boxes
    with post-recenter p50_abs > 30 mm (from recenter_audit.csv; val/test untouched).
  - real_v13_curated/train (90 frames, exact same 7 eps) to provide 200 real confirmed valid=0
    negative instances (0% synthetic replay).
Warm-started from checkpoints_v2/M1_v2_wls_best.pt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_irls import (
    FrustumDenseFusionPlaneNetV3,
    compute_v3_irls_loss,
    load_warmstart_weights,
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


def load_dirty_train_keys(audit_csv_path: str, max_p50_mm: float = 30.0) -> Set[Tuple[str, int]]:
    dirty: Set[Tuple[str, int]] = set()
    with open(audit_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["valid"] != "1":
                continue
            p50_a = float(row["p50_after_mm"]) if row["p50_after_mm"] else 0.0
            n1 = int(row["n_pts_1"])
            if p50_a > max_p50_mm or n1 < 15:
                stem = os.path.splitext(row["frame"])[0]
                dirty.add((stem, int(row["obj_id"])))
    return dirty


class FilteredVendorTrainDataset(CuratedBaleDataset):
    """Wraps CuratedBaleDataset to mask out known dirty training-only boxes (p50_after > 30mm or n_pts < 15)."""

    def __init__(self, *args, dirty_keys: Set[Tuple[str, int]], **kwargs):
        super().__init__(*args, **kwargs)
        self.dirty_keys = dirty_keys

    def __getitem__(self, idx: int) -> Dict:
        sample = super().__getitem__(idx)
        stem = sample["stem"]
        for inst in sample["instances"]:
            if (stem, int(inst["obj_id"])) in self.dirty_keys:
                inst["supervise_reg"] = np.float32(0.0)
                inst["supervise_valid"] = np.float32(0.0)
                inst["supervise_aux"] = np.float32(0.0)
        return sample


@torch.no_grad()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    ang_errs, ang_irls, z_abs_mm, z_irls_mm, z_sig_mm = [], [], [], [], []
    alphas, geo_oks, val_probs, val_gts = [], [], [], []

    for batch in loader:
        if batch.get("empty", False):
            continue
        batch_dev = move_batch(batch, device)
        preds = model(batch_dev, return_aux=False)

        sup_reg = batch_dev["supervise_reg"].cpu().numpy() > 0.5
        sup_val = batch_dev["supervise_valid"].cpu().numpy() > 0.5
        valid_gt = batch_dev["valid_gt"].cpu().numpy()
        n_gt = batch_dev["n_cam_gt"].cpu().numpy()
        z_gt = batch_dev["z_c_gt"].cpu().numpy()

        n_pred = preds["n_cam"].cpu().numpy()
        z_pred = preds["z_c"].cpu().numpy()
        n_wls = preds["n_cam_wls"].cpu().numpy()
        z_wls = preds["z_c_wls"].cpu().numpy()
        alp = preds["alpha"].cpu().numpy()
        gok = preds["geo_ok"].cpu().numpy()
        probs = torch.sigmoid(preds["valid_logit"]).cpu().numpy()

        reg_mask = sup_reg & (valid_gt > 0.5)
        if np.any(reg_mask):
            dots = np.clip(np.sum(n_pred[reg_mask] * n_gt[reg_mask], axis=-1), -1.0, 1.0)
            dots_w = np.clip(np.sum(n_wls[reg_mask] * n_gt[reg_mask], axis=-1), -1.0, 1.0)
            ang_errs.extend(np.degrees(np.arccos(dots)).tolist())
            ang_irls.extend(np.degrees(np.arccos(dots_w)).tolist())
            diff = (z_pred[reg_mask] - z_gt[reg_mask]) * 1000.0
            diff_w = (z_wls[reg_mask] - z_gt[reg_mask]) * 1000.0
            z_abs_mm.extend(np.abs(diff).tolist())
            z_irls_mm.extend(np.abs(diff_w).tolist())
            z_sig_mm.extend(diff.tolist())
            alphas.extend(alp[reg_mask].tolist())
            geo_oks.extend(gok[reg_mask].tolist())

        if np.any(sup_val):
            val_probs.extend(probs[sup_val].tolist())
            val_gts.extend((valid_gt[sup_val] > 0.5).astype(np.int64).tolist())

    ang_a = np.asarray(ang_errs, dtype=np.float64)
    angi_a = np.asarray(ang_irls, dtype=np.float64)
    za = np.asarray(z_abs_mm, dtype=np.float64)
    zi = np.asarray(z_irls_mm, dtype=np.float64)
    zs = np.asarray(z_sig_mm, dtype=np.float64)
    yt = np.asarray(val_gts, dtype=np.int64)
    yp = np.asarray(val_probs, dtype=np.float64)
    yhat = (yp >= 0.5).astype(np.int64)

    return {
        "n_deg": float(ang_a.mean()) if len(ang_a) else float("nan"),
        "n_p50": float(np.percentile(ang_a, 50)) if len(ang_a) else float("nan"),
        "n_p95": float(np.percentile(ang_a, 95)) if len(ang_a) else float("nan"),
        "n_irls_deg": float(angi_a.mean()) if len(angi_a) else float("nan"),
        "z_mm": float(za.mean()) if len(za) else float("nan"),
        "z_p50": float(np.percentile(za, 50)) if len(za) else float("nan"),
        "z_irls_mm": float(zi.mean()) if len(zi) else float("nan"),
        "z_bias": float(zs.mean()) if len(zs) else float("nan"),
        "alpha": float(np.mean(alphas)) if len(alphas) else 0.0,
        "geo_ok": float(np.mean(geo_oks)) if len(geo_oks) else 0.0,
        "f1": float(f1_score(yt, yhat, zero_division=0)) if len(yt) else 0.0,
        "auroc": float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else float("nan"),
        "fpB": float(yhat[yt == 0].mean() * 100.0) if np.any(yt == 0) else float("nan"),
        "n_reg": int(len(ang_a)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr-bb", type=float, default=8e-5)
    parser.add_argument("--lr-head", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ctx", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_ctx = not args.no_ctx
    model_name = "M1_v3_irls_ctx" if use_ctx else "M1_v3_irls"
    out_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_irls")
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt = os.path.join(out_dir, f"{model_name}_best.pt")
    hist_path = os.path.join(out_dir, f"{model_name}_history.json")

    vendor_dir = os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered")
    curated_dir = os.path.join(PROJECT_ROOT, "data/real_v13_curated")
    audit_csv = os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_shared/recenter_audit.csv")
    dirty_keys = load_dirty_train_keys(audit_csv, max_p50_mm=30.0)

    # Verify strict episode isolation before training
    v_sp = json.load(open(os.path.join(vendor_dir, "splits.json")))
    c_sp = json.load(open(os.path.join(curated_dir, "splits.json")))
    v_tr_eps = set(v_sp["split_episodes"]["train"])
    c_tr_eps = {c_sp["episode_map"][st] for st in c_sp["train"]}
    v_te_eps = set(v_sp["split_episodes"]["test"])
    assert c_tr_eps == v_tr_eps, f"Train episode mismatch: {c_tr_eps} vs {v_tr_eps}"
    assert len(v_tr_eps & v_te_eps) == 0, "Episode leakage detected!"

    v_train_ds = FilteredVendorTrainDataset(
        vendor_dir, split="train", augment=True, is_real=True,
        enable_geo_aug=True, dark_aug_prob=0.35, seed=args.seed, dirty_keys=dirty_keys,
    )
    c_train_ds = CuratedBaleDataset(
        curated_dir, split="train", augment=True, is_real=True,
        enable_geo_aug=True, dark_aug_prob=0.35, seed=args.seed + 100,
    )
    train_ds = ConcatDataset([v_train_ds, c_train_ds])

    v_val_ds = CuratedBaleDataset(vendor_dir, split="val", augment=False, is_real=True, enable_geo_aug=False, seed=args.seed)
    c_val_ds = CuratedBaleDataset(curated_dir, split="val", augment=False, is_real=True, enable_geo_aug=False, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=collate_curated_batch, worker_init_fn=worker_init_fn, pin_memory=True)
    v_val_loader = DataLoader(v_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=True)
    c_val_loader = DataLoader(c_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=True)

    init_ckpt = os.path.join(PROJECT_ROOT, "checkpoints_v2/M1_v2_wls_best.pt")
    if os.path.isfile(init_ckpt):
        model = FrustumDenseFusionPlaneNetV3(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=use_ctx).to(device)
        miss, unexp = load_warmstart_weights(model, init_ckpt)
    else:
        print(f"[INFO] {init_ckpt} not found; initializing backbone from ImageNet ResNet18.", flush=True)
        model = FrustumDenseFusionPlaneNetV3(img_ch=32, pt_ch=12, pretrained=True, include_aux=True, use_inter_ctx=use_ctx).to(device)
        init_ckpt = "torchvision_resnet18_imagenet"
        miss, unexp = [], []
    init_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()

    print(f"=== TRAINING {model_name} (100% REAL: {len(v_train_ds)} vendor + {len(c_train_ds)} curated = {len(train_ds)} frames, dirty_masked={len(dirty_keys)}) ===", flush=True)
    print(f"Params={n_params:,} | warmstart={init_ckpt} (miss={len(miss)}, unexp={len(unexp)}) | git={git_hash}", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.img_backbone.parameters(), "lr": args.lr_bb},
            {"params": model.inst_head.parameters(), "lr": args.lr_head},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    ep0_v = evaluate_loader(model, v_val_loader, device)
    ep0_c = evaluate_loader(model, c_val_loader, device)
    print(
        f"[{model_name} Ep00] v_val n={ep0_v['n_deg']:.2f}(irls={ep0_v['n_irls_deg']:.2f}) z={ep0_v['z_mm']:.1f}mm(irls={ep0_v['z_irls_mm']:.1f}) alp={ep0_v['alpha']:.2f} | "
        f"c_val n={ep0_c['n_deg']:.2f} z={ep0_c['z_mm']:.1f}mm f1={ep0_c['f1']:.4f} fpB={ep0_c['fpB']:.1f}%",
        flush=True,
    )

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_epoch = -1
    total_opt_steps = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        ep_losses = {k: [] for k in ("total", "loss_n", "loss_z", "loss_geo", "loss_valid", "loss_irls", "loss_alpha", "loss_pt_weight")}
        for batch in train_loader:
            if batch.get("empty", False):
                continue
            batch_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_dev, return_aux=True)
            ld = compute_v3_irls_loss(preds, batch_dev)
            assert torch.isfinite(ld["total"]), f"Non-finite loss ep={ep}"
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_opt_steps += 1
            for k in ep_losses:
                ep_losses[k].append(float(ld[k].detach().item()))

        max_bn = get_max_bn_running_var(model)
        assert max_bn < 500.0, f"BN var exploded ep={ep}: {max_bn}"
        scheduler.step()

        tr = {k: float(np.mean(v)) for k, v in ep_losses.items()}
        vv = evaluate_loader(model, v_val_loader, device)
        cv = evaluate_loader(model, c_val_loader, device)
        score = vv["n_deg"] + 0.1 * vv["z_mm"] + 0.5 * cv["n_deg"] + 5.0 * (1.0 - cv["f1"])
        dt = time.time() - t0

        is_best = score < best_score
        if is_best:
            best_score = score
            best_epoch = ep
            torch.save(
                {
                    "model": model_name,
                    "use_inter_ctx": use_ctx,
                    "init_source": os.path.abspath(init_ckpt),
                    "epoch": ep,
                    "total_opt_steps": total_opt_steps,
                    "git_hash": git_hash,
                    "state_dict": model.state_dict(),
                    "vendor_val": vv,
                    "curated_val": cv,
                    "val_score": score,
                    "max_bn_running_var": max_bn,
                },
                best_ckpt,
            )

        if ep == 1 or ep % 5 == 0 or ep == args.epochs or is_best:
            print(
                f"[{model_name} Ep {ep:02d}/{args.epochs:02d}] ({dt:.1f}s) "
                f"tr={tr['total']:.3f}(n={tr['loss_n']:.4f},z={tr['loss_z']:.4f},irls={tr['loss_irls']:.3f},a={tr['loss_alpha']:.4f}) | "
                f"v_val n={vv['n_deg']:.2f}(p50={vv['n_p50']:.2f},irls={vv['n_irls_deg']:.2f}) z={vv['z_mm']:.1f}mm alp={vv['alpha']:.2f} | "
                f"c_val n={cv['n_deg']:.2f} z={cv['z_mm']:.1f} f1={cv['f1']:.4f} fpB={cv['fpB']:.1f}% sc={score:.2f} bn={max_bn:.1f}"
                + (" *BEST*" if is_best else ""),
                flush=True,
            )
        history.append({
            "epoch": ep,
            "elapsed_s": round(dt, 2),
            "opt_steps_cum": total_opt_steps,
            "train": tr,
            "vendor_val": vv,
            "curated_val": cv,
            "val_score": score,
            "max_bn_running_var": max_bn,
            "is_best": is_best,
        })

    final_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    param_l2_delta = float(torch.norm(final_param_vec - init_param_vec).item())
    ckpt_sha = file_sha256(best_ckpt)
    ckpt_mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(best_ckpt)))

    summary = {
        "model": model_name,
        "use_inter_ctx": use_ctx,
        "init_source": os.path.abspath(init_ckpt),
        "git_hash": git_hash,
        "seed": args.seed,
        "epochs": args.epochs,
        "total_opt_steps": total_opt_steps,
        "param_l2_delta": param_l2_delta,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "best_ckpt_abs_path": os.path.abspath(best_ckpt),
        "best_ckpt_mtime": ckpt_mtime,
        "best_ckpt_sha256": ckpt_sha,
        "history": history,
    }
    with open(hist_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"FINISHED {model_name}: best_ep={best_epoch}, best_score={best_score:.3f}, opt_steps={total_opt_steps}, param_delta={param_l2_delta:.3f}, sha256={ckpt_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
