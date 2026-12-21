"""End-to-end fine-tuning of M1_v3_mh_irls_ctx (33-Hypothesis Consensus + 2-Step IRLS + Inter-Instance Context).

Warm-started 100% cleanly from checkpoints_v3_irls/M1_v3_irls_ctx_best.pt (missing=0, unexpected=0).
Uses 100% real training data strictly from the 7 train episodes (339 vendor_recentered + 90 curated),
with neg_valid_weight=12.0 to calibrate valid_head decision threshold at 0.5.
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
from torch.utils.data import ConcatDataset, DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.train_v3_irls import (
    FilteredVendorTrainDataset,
    evaluate_loader,
    file_sha256,
    get_max_bn_running_var,
    load_dirty_train_keys,
    move_batch,
    set_seed,
)
from src.models.plan2_v3_irls import compute_v3_irls_loss
from src.models.plan2_v3_mh_irls import FrustumDenseFusionPlaneNetV3MH, load_v3mh_warmstart
from src.real_dataset import CuratedBaleDataset, collate_curated_batch, worker_init_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr-bb", type=float, default=3e-5)
    parser.add_argument("--lr-head", type=float, default=1.5e-4)
    parser.add_argument("--neg-valid-weight", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "M1_v3_mh_irls_ctx"
    out_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls")
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt = os.path.join(out_dir, f"{model_name}_best.pt")
    hist_path = os.path.join(out_dir, f"{model_name}_history.json")

    vendor_dir = os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered")
    curated_dir = os.path.join(PROJECT_ROOT, "data/real_v13_curated")
    audit_csv = os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_shared/recenter_audit.csv")
    dirty_keys = load_dirty_train_keys(audit_csv, max_p50_mm=30.0)

    v_sp = json.load(open(os.path.join(vendor_dir, "splits.json")))
    c_sp = json.load(open(os.path.join(curated_dir, "splits.json")))
    v_tr_eps = set(v_sp["split_episodes"]["train"])
    c_tr_eps = {c_sp["episode_map"][st] for st in c_sp["train"]}
    v_te_eps = set(v_sp["split_episodes"]["test"])
    assert c_tr_eps == v_tr_eps and len(v_tr_eps & v_te_eps) == 0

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

    model = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device)
    init_ckpt = os.path.join(PROJECT_ROOT, "checkpoints_v3_irls/M1_v3_irls_ctx_best.pt")
    miss, unexp = load_v3mh_warmstart(model, init_ckpt)
    assert len(miss) == 0 and len(unexp) == 0
    init_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()

    print(f"=== FINE-TUNING {model_name} (100% REAL 429f, neg_valid_weight={args.neg_valid_weight}) ===", flush=True)
    ep0_v = evaluate_loader(model, v_val_loader, device)
    ep0_c = evaluate_loader(model, c_val_loader, device)
    ep0_score = ep0_v["n_deg"] + 0.1 * ep0_v["z_mm"] + 0.5 * ep0_c["n_deg"] + 5.0 * (1.0 - ep0_c["f1"])
    print(
        f"[{model_name} Ep00] v_val n={ep0_v['n_deg']:.2f}(p50={ep0_v['n_p50']:.2f},irls={ep0_v['n_irls_deg']:.2f}) z={ep0_v['z_mm']:.1f}mm alp={ep0_v['alpha']:.2f} | "
        f"c_val n={ep0_c['n_deg']:.2f} z={ep0_c['z_mm']:.1f}mm f1={ep0_c['f1']:.4f} fpB={ep0_c['fpB']:.1f}% sc={ep0_score:.2f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.img_backbone.parameters(), "lr": args.lr_bb},
            {"params": model.inst_head.parameters(), "lr": args.lr_head},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_epoch = -1
    total_opt_steps = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        ep_losses = {k: [] for k in ("total", "loss_n", "loss_z", "loss_geo", "loss_valid", "loss_irls", "loss_alpha")}
        for batch in train_loader:
            if batch.get("empty", False):
                continue
            batch_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_dev, return_aux=True)
            ld = compute_v3_irls_loss(preds, batch_dev, neg_valid_weight=args.neg_valid_weight)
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
                    "use_inter_ctx": True,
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
                f"tr={tr['total']:.3f}(n={tr['loss_n']:.4f},z={tr['loss_z']:.4f},v={tr['loss_valid']:.3f},irls={tr['loss_irls']:.3f}) | "
                f"v_val n={vv['n_deg']:.2f}(p50={vv['n_p50']:.2f},irls={vv['n_irls_deg']:.2f}) z={vv['z_mm']:.1f}mm alp={vv['alpha']:.2f} | "
                f"c_val n={cv['n_deg']:.2f} z={cv['z_mm']:.1f} f1={cv['f1']:.4f} fpB={cv['fpB']:.1f}% sc={score:.2f} bn={max_bn:.1f}"
                + (" *BEST*" if is_best else ""),
                flush=True,
            )
        history.append({
            "epoch": ep, "elapsed_s": round(dt, 2), "opt_steps_cum": total_opt_steps,
            "train": tr, "vendor_val": vv, "curated_val": cv, "val_score": score,
            "max_bn_running_var": max_bn, "is_best": is_best,
        })

    final_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    param_l2_delta = float(torch.norm(final_param_vec - init_param_vec).item())
    ckpt_sha = file_sha256(best_ckpt)
    summary = {
        "model": model_name,
        "init_source": os.path.abspath(init_ckpt),
        "git_hash": git_hash,
        "epochs": args.epochs,
        "neg_valid_weight": args.neg_valid_weight,
        "total_opt_steps": total_opt_steps,
        "param_l2_delta": param_l2_delta,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "best_ckpt_abs_path": os.path.abspath(best_ckpt),
        "best_ckpt_sha256": ckpt_sha,
        "history": history,
    }
    with open(hist_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"FINISHED {model_name}: best_ep={best_epoch}, best_score={best_score:.3f}, opt_steps={total_opt_steps}, param_delta={param_l2_delta:.3f}, sha256={ckpt_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
