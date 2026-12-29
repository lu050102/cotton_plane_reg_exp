"""Train or fine-tune M1_v3_mh_irls_ctx (33-Hypothesis Consensus + 2-Step IRLS + Inter-Instance Context).

Works out-of-the-box in TWO modes automatically:
  1. Standalone 500-frame mode (when only data/vendor_batch1_500_recentered exists):
     Initializes backbone from ImageNet ResNet18 and trains directly on the 339 train / 60 val frames.
  2. Full warm-start mode (when checkpoints_v3_irls/M1_v3_irls_ctx_best.pt and data/real_v13_curated exist):
     Warm-starts from V3 checkpoint and includes the 200 real valid=0 negative instances from the same 7 train episodes.
"""

from __future__ import annotations

import argparse
import json
import os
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
from src.models.plan2_v3_mh_irls import FrustumDenseFusionPlaneNetV3MH, load_v3mh_warmstart, compute_p2_query_matching_loss
from src.real_dataset import CuratedBaleDataset, collate_curated_batch, worker_init_fn


def build_gt_plane_local(batch: Dict[str, Any], device) -> Dict[str, torch.Tensor]:
    """P2 matching: convert GT plane (n_cam_gt, z_c_gt, r_c, R_frustum) to local-plane (a, b, c).

    Local plane convention matches LearnedPlanQuerySolver: z = a*x + b*y + c with
    n_loc_raw = [a, b, -1], n_cam_raw = R_frustum^T @ n_loc_raw, then flip so n_cam_z < 0.
    Here we invert: n_loc = R_frustum @ n_cam_gt, a = n_loc_x / (-n_loc_z), b = n_loc_y / (-n_loc_z),
    c = z_loc_gt - a*x_c - b*y_c, where (x_c, y_c, z_c) = R_frustum @ (z_c_gt * r_c).
    All in float32, with safe clamping for near-parallel planes.
    """
    R = batch["R_frustum"].to(device).float()          # (M, 3, 3)
    r_c = batch["r_c"].to(device).float()              # (M, 3)
    n_cam = batch["n_cam_gt"].to(device).float()       # (M, 3)
    z_c = batch["z_c_gt"].to(device).float()           # (M,)

    # n_cam is oriented toward camera (z < 0). Align sign with solver convention.
    n_cam = n_cam * torch.where(n_cam[:, 2:3] > 0.0, -1.0, 1.0)
    n_loc = torch.bmm(R, n_cam.unsqueeze(-1)).squeeze(-1)          # (M,3)
    neg_nz = (-n_loc[:, 2]).clamp(min=0.15)                         # exclude grazing
    a = (n_loc[:, 0] / neg_nz).clamp(-5.0, 5.0)
    b = (n_loc[:, 1] / neg_nz).clamp(-5.0, 5.0)
    # world point on GT plane: p_cam = z_c * r_c -> p_loc = R @ p_cam
    p_loc = torch.bmm(R, (z_c.unsqueeze(-1) * r_c).unsqueeze(-1)).squeeze(-1)   # (M,3)
    c = (p_loc[:, 2] - a * p_loc[:, 0] - b * p_loc[:, 1]).clamp(-1.5, 1.5)
    return {"a": a, "b": b, "c": c}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M1_v3_mh_irls_ctx on cotton-bale plane dataset.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr-bb", type=float, default=None, help="Backbone LR (auto: 1e-4 scratch / 3e-5 warmstart)")
    parser.add_argument("--lr-head", type=float, default=None, help="Head LR (auto: 5e-4 scratch / 1.5e-4 warmstart)")
    parser.add_argument("--neg-valid-weight", type=float, default=12.0)
    parser.add_argument("--w-outlier", type=float, default=0.0,
                        help="训练期离群点权重抑制系数：对 aux_lbl==0 且 |d_gt|>0.05m 的点额外压权重（0=关闭，默认不变）")
    parser.add_argument("--w-rank", type=float, default=0.0,
                        help="P3: pairwise ranking 系数，要求主体点权重排名高于离群点（只约束相对次序）")
    parser.add_argument("--rank-margin", type=float, default=0.5,
                        help="P3: ranking hinge margin（logit 差，0.5≈权重差 0.06）")
    parser.add_argument("--from-scratch", action="store_true", help="Ignore existing checkpoints_v3_irls and train from ImageNet ResNet18")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-cross-attn", action="store_true", help="P0: enable point-query -> RoI 8x8 cross-modal attention")
    parser.add_argument("--use-point-sa", action="store_true", help="P1: enable point-token global self-attention fusion (residual)")
    parser.add_argument("--ctx-layers", type=int, default=1, help="P1: number of inter-instance decoder layers (1 = legacy single block)")
    parser.add_argument("--use-learned-query", action="store_true", help="P2: K learned plan queries replace 33 manual hypotheses")
    parser.add_argument("--k-queries", type=int, default=16, help="P2: number of learned plan queries")
    parser.add_argument("--robust-kernel", type=str, default="cauchy", choices=["cauchy", "huber", "tukey"],
                        help="P4: IRLS 鲁棒核（cauchy=基线, huber, tukey）；只改求解器权函数，不碰 weight_head/训练损失")
    parser.add_argument("--robust-iters", type=int, default=2, help="P4: IRLS 抛光步数（默认 2，与基线一致）")
    parser.add_argument("--robust-sigma1", type=float, default=None, help="P4: 第一步 IRLS 尺度（默认 None=沿用 0.028）")
    parser.add_argument("--robust-sigma2", type=float, default=None, help="P4: 后续步 IRLS 尺度（默认 None=沿用 0.018）")
    parser.add_argument("--robust-c", type=float, default=1.0, help="P4: 核的阈值倍数（huber/tukey 的 c；cauchy 下等价 1）")
    parser.add_argument("--tag", type=str, default="", help="Optional tag appended to model/ckpt name, e.g. p0")
    parser.add_argument("--init-from", type=str, default="", help="Optional warmstart ckpt overriding the default v3 init path")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (CPU - training will be slow!)"), flush=True)

    model_name = "M1_v3_mh_irls_ctx" + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls")
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt = os.path.join(out_dir, f"{model_name}_best.pt")
    hist_path = os.path.join(out_dir, f"{model_name}_history.json")

    vendor_dir = os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered")
    curated_dir = os.path.join(PROJECT_ROOT, "data/real_v13_curated")
    audit_csv = os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_shared/recenter_audit.csv")

    if not os.path.isdir(vendor_dir):
        raise FileNotFoundError(
            f"找不到数据集目录: {vendor_dir}\n"
            f"请先运行: python scripts/prepare_from_vendor_zip.py --zip-path <你的压缩包路径>"
        )

    dirty_keys = load_dirty_train_keys(audit_csv, max_p50_mm=30.0) if os.path.isfile(audit_csv) else set()
    v_sp = json.load(open(os.path.join(vendor_dir, "splits.json"), "r", encoding="utf-8"))
    v_tr_eps = set(v_sp["split_episodes"]["train"])
    v_te_eps = set(v_sp["split_episodes"]["test"])
    assert len(v_tr_eps & v_te_eps) == 0, "Train/test episode leakage detected!"

    v_train_ds = FilteredVendorTrainDataset(
        vendor_dir, split="train", augment=True, is_real=True,
        enable_geo_aug=True, dark_aug_prob=0.35, seed=args.seed, dirty_keys=dirty_keys,
    )
    has_curated = os.path.isfile(os.path.join(curated_dir, "splits.json"))
    if has_curated:
        c_sp = json.load(open(os.path.join(curated_dir, "splits.json"), "r", encoding="utf-8"))
        c_tr_eps = {c_sp["episode_map"][st] for st in c_sp["train"]}
        assert c_tr_eps == v_tr_eps, f"Episode mismatch between curated and vendor train splits: {c_tr_eps} vs {v_tr_eps}"
        c_train_ds = CuratedBaleDataset(
            curated_dir, split="train", augment=True, is_real=True,
            enable_geo_aug=True, dark_aug_prob=0.35, seed=args.seed + 100,
        )
        train_ds = ConcatDataset([v_train_ds, c_train_ds])
        c_val_ds = CuratedBaleDataset(curated_dir, split="val", augment=False, is_real=True, enable_geo_aug=False, seed=args.seed)
        c_val_loader = DataLoader(c_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_curated_batch, pin_memory=(device.type == "cuda"))
    else:
        print("[INFO] data/real_v13_curated 未检测到，自动以纯 500 帧独立模式运行（仅使用 vendor_batch1_500_recentered）。", flush=True)
        train_ds = v_train_ds
        c_val_loader = None

    v_val_ds = CuratedBaleDataset(vendor_dir, split="val", augment=False, is_real=True, enable_geo_aug=False, seed=args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_curated_batch,
        worker_init_fn=worker_init_fn, pin_memory=(device.type == "cuda"),
    )
    v_val_loader = DataLoader(
        v_val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_curated_batch,
        pin_memory=(device.type == "cuda"),
    )

    init_ckpt = args.init_from if args.init_from else os.path.join(PROJECT_ROOT, "checkpoints_v3_irls/M1_v3_irls_ctx_best.pt")
    use_warmstart = (not args.from_scratch) and os.path.isfile(init_ckpt)
    if use_warmstart:
        model = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True, use_cross_attn=args.use_cross_attn, use_point_sa=args.use_point_sa, ctx_layers=args.ctx_layers, use_learned_query=args.use_learned_query, k_queries=args.k_queries, robust_kernel=args.robust_kernel, robust_iters=args.robust_iters, robust_sigma1=args.robust_sigma1, robust_sigma2=args.robust_sigma2, robust_c=args.robust_c).to(device)
        miss, unexp = load_v3mh_warmstart(model, init_ckpt)
        new_prefixes = ("point_sa", "ctx_blocks", "cross_attn", "wls_solver")
        assert len(unexp) == 0 and all(any(p in k for p in new_prefixes) for k in miss), f"unexpected missing={miss} unexpected={unexp}"
        if miss:
            print(f"[INFO] warmstart: {len(miss)} new P0/P1 params randomly initialized (output projs zero-init).", flush=True)
        lr_bb = args.lr_bb if args.lr_bb is not None else 3e-5
        lr_head = args.lr_head if args.lr_head is not None else 1.5e-4
        init_src = os.path.abspath(init_ckpt)
    else:
        print("[INFO] 从 ImageNet ResNet18 预训练骨干起步训练 M1_v3_mh_irls_ctx。", flush=True)
        model = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=True, include_aux=True, use_inter_ctx=True, use_cross_attn=args.use_cross_attn, use_point_sa=args.use_point_sa, ctx_layers=args.ctx_layers, use_learned_query=args.use_learned_query, k_queries=args.k_queries, robust_kernel=args.robust_kernel, robust_iters=args.robust_iters, robust_sigma1=args.robust_sigma1, robust_sigma2=args.robust_sigma2, robust_c=args.robust_c).to(device)
        lr_bb = args.lr_bb if args.lr_bb is not None else 1.5e-4
        lr_head = args.lr_head if args.lr_head is not None else 8e-4
        init_src = "torchvision_resnet18_imagenet"

    init_param_vec = torch.cat([p.detach().float().flatten() for p in model.parameters() if p.requires_grad]).cpu()
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        git_hash = "unknown"

    print(f"=== TRAINING {model_name} (frames/ep={len(train_ds)}, epochs={args.epochs}, lr_bb={lr_bb}, lr_head={lr_head}) ===", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.img_backbone.parameters(), "lr": lr_bb},
            {"params": model.inst_head.parameters(), "lr": lr_head},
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
        ep_losses = {k: [] for k in ("total", "loss_n", "loss_z", "loss_geo", "loss_valid", "loss_irls", "loss_alpha", "loss_query", "loss_outlier_w", "loss_rank")}
        for batch in train_loader:
            if batch.get("empty", False):
                continue
            batch_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            gt_plane = build_gt_plane_local(batch_dev, device) if args.use_learned_query else None
            preds = model(batch_dev, return_aux=True, gt_plane=gt_plane)
            ld = compute_v3_irls_loss(preds, batch_dev, neg_valid_weight=args.neg_valid_weight,
                                      w_outlier=args.w_outlier, w_rank=args.w_rank, rank_margin=args.rank_margin)
            if args.use_learned_query:
                qloss = compute_p2_query_matching_loss(preds, batch_dev)
                lq = qloss["loss_query"]
                if torch.isfinite(lq):
                    ld["loss_query"] = lq
                    ld["total"] = ld["total"] + lq
            assert torch.isfinite(ld["total"]), f"Non-finite loss ep={ep}"
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_opt_steps += 1
            for k in ep_losses:
                if k in ld:
                    ep_losses[k].append(float(ld[k].detach().item()))

        max_bn = get_max_bn_running_var(model)
        assert max_bn < 500.0, f"BN var exploded ep={ep}: {max_bn}"
        scheduler.step()

        tr = {k: float(np.mean(v)) if v else 0.0 for k, v in ep_losses.items()}
        vv = evaluate_loader(model, v_val_loader, device)
        if c_val_loader is not None:
            cv = evaluate_loader(model, c_val_loader, device)
            score = vv["n_deg"] + 0.1 * vv["z_mm"] + 0.5 * cv["n_deg"] + 5.0 * (1.0 - cv["f1"])
        else:
            cv = None
            score = vv["n_deg"] + 0.1 * vv["z_mm"]
        dt = time.time() - t0

        is_best = score < best_score
        if is_best:
            best_score = score
            best_epoch = ep
            torch.save(
                {
                    "model": model_name,
                    "use_inter_ctx": True,
                    "use_cross_attn": bool(args.use_cross_attn),
                    "use_point_sa": bool(args.use_point_sa),
                    "ctx_layers": int(args.ctx_layers),
                    "use_learned_query": bool(args.use_learned_query),
                    "k_queries": int(args.k_queries),
                    "robust_kernel": str(args.robust_kernel),
                    "robust_iters": int(args.robust_iters),
                    "robust_sigma1": args.robust_sigma1,
                    "robust_sigma2": args.robust_sigma2,
                    "robust_c": float(args.robust_c),
                    "init_source": init_src,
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

        cv_str = f" | c_val n={cv['n_deg']:.2f} z={cv['z_mm']:.1f} f1={cv['f1']:.4f}" if cv is not None else ""
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or is_best:
            print(
                f"[{model_name} Ep {ep:02d}/{args.epochs:02d}] ({dt:.1f}s) "
                f"tr={tr['total']:.3f}(n={tr['loss_n']:.4f},z={tr['loss_z']:.4f},irls={tr['loss_irls']:.3f}) | "
                f"val n={vv['n_deg']:.2f}(p50={vv['n_p50']:.2f},irls={vv['n_irls_deg']:.2f}) z={vv['z_mm']:.1f}mm alp={vv['alpha']:.2f}"
                f"{cv_str} sc={score:.2f} bn={max_bn:.1f}"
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
        "use_cross_attn": bool(args.use_cross_attn),
        "use_point_sa": bool(args.use_point_sa),
        "ctx_layers": int(args.ctx_layers),
        "use_learned_query": bool(args.use_learned_query),
        "k_queries": int(args.k_queries),
        "robust_kernel": str(args.robust_kernel),
        "robust_iters": int(args.robust_iters),
        "robust_sigma1": args.robust_sigma1,
        "robust_sigma2": args.robust_sigma2,
        "robust_c": float(args.robust_c),
        "init_source": init_src,
        "git_hash": git_hash,
        "epochs": args.epochs,
        "total_opt_steps": total_opt_steps,
        "param_l2_delta": param_l2_delta,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "best_ckpt_abs_path": os.path.abspath(best_ckpt),
        "best_ckpt_sha256": ckpt_sha,
        "history": history,
    }
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"FINISHED {model_name}: best_ep={best_epoch}, best_score={best_score:.3f}, ckpt={best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
