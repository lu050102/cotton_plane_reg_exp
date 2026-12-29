"""P4: compare P0P1 baseline vs solver-side robust kernel (huber / tukey) — weight_head untouched.

评测口径与 eval_ow_compare.py 一致（test 101 帧, n_reg=2284）。
核参数二选一：ckpt 里读（训练时已设），或环境变量 CP_RL_* 覆盖；脚本负责在每次前向内设置环境。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.plan2_v3_mh_irls import FrustumDenseFusionPlaneNetV3MH
from src.real_dataset import CuratedBaleDataset, collate_curated_batch
from scripts.eval_v3_irls import file_sha256, move_batch, compute_metrics


def load_model(ckpt_path: str, device, overrides: dict | None = None):
    """按 ckpt 记录的开关构造模型（P0P1 全开 + 训练时的鲁棒核参数）。"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kw = dict(
        use_cross_attn=bool(ck.get("use_cross_attn", False)),
        use_point_sa=bool(ck.get("use_point_sa", False)),
        ctx_layers=int(ck.get("ctx_layers", 1)),
        use_learned_query=bool(ck.get("use_learned_query", False)),
        k_queries=int(ck.get("k_queries", 16)),
        robust_kernel=str(ck.get("robust_kernel", "cauchy")),
        robust_iters=int(ck.get("robust_iters", 2)),
        robust_sigma1=ck.get("robust_sigma1", None),
        robust_sigma2=ck.get("robust_sigma2", None),
        robust_c=float(ck.get("robust_c", 1.0)),
    )
    if overrides:
        kw.update(overrides)
    m = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=True,
        use_inter_ctx=True, **kw,
    ).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m, ck, kw


@torch.no_grad()
def eval_full(model, loader, device, env: dict | None = None):
    if env is not None:
        for k in list(os.environ):
            if k.startswith("CP_RL_"):
                del os.environ[k]
        os.environ.update({k: str(v) for k, v in env.items()})
    ang, zabs, zsig, bp50 = [], [], [], []
    val_gts, val_probs, alphas = [], [], []
    w_scores, w_labels = [], []
    for batch in loader:
        if batch.get("empty", False):
            continue
        sup_reg = batch["supervise_reg"].numpy() > 0.5
        sup_val = batch["supervise_valid"].numpy() > 0.5
        valid_gt = batch["valid_gt"].numpy()
        n_gt = batch["n_cam_gt"].numpy()
        z_gt = batch["z_c_gt"].numpy()
        r_c = batch["r_c"].numpy()
        pt_cam = batch["pt_cam_sample"].numpy()
        pt_val = batch["pt_valid"].numpy() > 0.5
        aux_lbl = batch["aux_lbl"].numpy()

        bd = move_batch(batch, device)
        preds = model(bd, return_aux=False)
        n_pred = preds["n_cam"].cpu().numpy()
        z_pred = preds["z_c"].cpu().numpy()
        probs = torch.sigmoid(preds["valid_logit"]).cpu().numpy()
        alp = preds["alpha"].cpu().numpy()
        w_sem = preds["pt_w_raw"].cpu().numpy()
        for i in range(len(w_sem)):
            pv = pt_val[i]
            if pv.sum() < 1:
                continue
            lab = aux_lbl[i].copy()
            keep = pv & ((lab == 2) | (lab == 0) | (lab == -1))
            if keep.sum() < 2:
                continue
            y = (lab[keep] == 2).astype(np.int64)
            if len(np.unique(y)) == 2:
                w_scores.append(w_sem[i][keep])
                w_labels.append(y)

        reg_mask = sup_reg & (valid_gt > 0.5)
        for i in np.nonzero(reg_mask)[0]:
            cos_a = float(np.clip(np.dot(n_pred[i], n_gt[i]), -1.0, 1.0))
            ang.append(float(np.degrees(np.arccos(cos_a))))
            dz = float((z_pred[i] - z_gt[i]) * 1000.0)
            zabs.append(abs(dz)); zsig.append(dz); alphas.append(float(alp[i]))
            bm = pt_val[i] & (aux_lbl[i] == 2)
            if np.any(bm):
                pc_hat = z_pred[i] * r_c[i]
                bp50.append(float(np.median(np.abs((pt_cam[i][bm] - pc_hat[None, :]) @ n_pred[i]) * 1000.0)))
        if np.any(sup_val):
            val_probs.extend(probs[sup_val].tolist())
            val_gts.extend((valid_gt[sup_val] > 0.5).astype(np.int64).tolist())

    out = compute_metrics(ang, zabs, zsig, bp50, val_gts, val_probs, alphas, 1)
    if w_scores:
        ws = np.concatenate(w_scores); wl = np.concatenate(w_labels)
        out["pt_weight_auroc"] = round(float(roc_auc_score(wl, ws)), 4)
        out["body_w_mean"] = round(float(ws[wl == 1].mean()), 4)
        out["nonbody_w_mean"] = round(float(ws[wl == 0].mean()), 4)
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls")
    # (名称, ckpt, 环境变量覆盖 None=按 ckpt 自身参数)
    specs = [
        ("P0P1_base", os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_p0p1_best.pt"), None),
        ("P0P1_hub", os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_p0p1_hub_best.pt"), None),
        ("P0P1_tuk", os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_p0p1_tuk_best.pt"), None),
        # 不重训的核参数扫描（在 P0P1 权重上直接套核，用环境变量 CP_RL_* 覆盖）
        ("P0P1+tuk c1.5 (no-retrain)", os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_p0p1_best.pt"),
         {"CP_RL_KERNEL": "tukey", "CP_RL_C": "1.5"}),
        ("P0P1+hub c1.0 (no-retrain)", os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_p0p1_best.pt"),
         {"CP_RL_KERNEL": "huber", "CP_RL_C": "1.0"}),
    ]
    ds = CuratedBaleDataset(os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"),
                            split="test", augment=False, is_real=True, enable_geo_aug=False, seed=42)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate_curated_batch, pin_memory=True)

    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "suites": {}}
    for name, ckpt, env in specs:
        if not os.path.isfile(ckpt):
            print(f"[skip] {name}: missing {ckpt}")
            continue
        model, ck, kw = load_model(ckpt, device)
        t0 = time.time()
        res = eval_full(model, loader, device, env=env)
        res["ckpt_sha256"] = file_sha256(ckpt)
        res["robust_kernel"] = kw["robust_kernel"]
        res["robust_iters"] = kw["robust_iters"]
        res["robust_sigma1"] = kw["robust_sigma1"]
        res["robust_sigma2"] = kw["robust_sigma2"]
        res["robust_c"] = kw["robust_c"]
        report["suites"][name] = res
        print(f"{name:12s} | n={res['ang_mean_deg']:.2f} (p50={res['ang_p50_deg']:.2f}, p95={res['ang_p95_deg']:.2f}, <3d={res['ang_lt_3deg_pct']:.1f}%)"
              f" | z={res['z_mae_mm']:.2f}mm | bp50={res['body_p50_mm']:.1f}"
              f" | f1={res.get('valid_f1')} auroc={res.get('valid_auroc')}"
              f" | pt_w={res.get('pt_weight_auroc')} body_w={res.get('body_w_mean')} nonbody_w={res.get('nonbody_w_mean')}"
              f" | {time.time()-t0:.1f}s", flush=True)

    out_path = os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "eval_p0p1_rk_compare.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
