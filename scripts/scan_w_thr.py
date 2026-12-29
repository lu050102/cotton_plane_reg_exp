"""推理期硬剔除（w_thr）阈值扫描：P0P1 模型。默认只读，不改权重。

扫描 `w_solver` 的 w_thr ∈ {0.0, 0.1, ..., 0.7}，在 test 101 帧上按 eval_p0p1_compare 同口径统计：
角度误差 / z 误差 / valid 指标 / 点权重指标，以及 bad 组（离群权重 > 主体权重）与离群占比最高 25% 子集，
另外给出 avg 保留下来的点数占比和被剔除点里离群点比例。

用法：
    python scripts/scan_w_thr.py
    python scripts/scan_w_thr.py --thrs 0.0,0.2,0.4,0.6 --batch-size 4
"""
from __future__ import annotations

import argparse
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
from scripts.eval_v3_irls import move_batch, compute_metrics


def load_model(ckpt_path: str, device):
    m = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=True,
        use_inter_ctx=True, use_cross_attn=True,
        use_point_sa=True, ctx_layers=2,
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


@torch.no_grad()
def collect(loader, model, device, thr):
    """以 model.inst_head.wls_solver.w_thr = thr 真跑一遍前向（内存友好，不堆全部点张量）。"""
    rows = []
    model.inst_head.wls_solver.w_thr = float(thr)
    for batch in loader:
        if batch.get("empty", False):
            continue
        sup_reg = batch["supervise_reg"].numpy() > 0.5
        sup_val = batch["supervise_valid"].numpy() > 0.5
        valid_gt = batch["valid_gt"].numpy()
        z_gt = batch["z_c_gt"].numpy()
        n_gt = batch["n_cam_gt"].numpy()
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
        w = preds["pt_w_raw"].cpu().numpy()  # (B, N) 截断后的 w_sem

        reg_mask = sup_reg & (valid_gt > 0.5)
        for i in np.nonzero(reg_mask)[0]:
            vi = pt_val[i]
            body = vi & (aux_lbl[i] == 2)
            bg = vi & ((aux_lbl[i] == 0) | (aux_lbl[i] == -1))
            cos_a = float(np.clip(np.dot(n_pred[i], n_gt[i]), -1.0, 1.0))
            ang = float(np.degrees(np.arccos(cos_a)))
            dz = float((z_pred[i] - z_gt[i]) * 1000.0)
            bp = np.nan
            if body.sum() > 0:
                pc_hat = z_pred[i] * r_c[i]
                bp = float(np.median(np.abs((pt_cam[i][body] - pc_hat[None, :]) @ n_pred[i]) * 1000.0))
            rows.append(dict(
                ang=ang, dz=dz, bp=bp, alpha=float(alp[i]),
                w=w[i].copy(), valid=vi, body=body, out=bg,
                wb=float(w[i][body].mean()) if body.sum() else np.nan,
                wo=float(w[i][bg].mean()) if bg.sum() else np.nan,
                frac_out=float(bg.sum() / max(1, vi.sum())),
            ))
        if np.any(sup_val):
            rows.append(dict(_valid=True,
                             probs=probs[sup_val].copy(),
                             gts=(valid_gt[sup_val] > 0.5).astype(np.int64)))
    return rows


def apply_thr(w, thr, pv):
    """与 solver 里的硬剔除完全一致的 numpy 版（含 top-3 保底）。"""
    ww = w.copy()
    if thr > 0.0:
        keep = (ww >= thr).astype(np.float64)
        k = min(3, ww.shape[0])
        top = np.argpartition(-ww, k - 1)[:k]
        floor = np.zeros_like(keep)
        floor[top] = 1.0
        keep = np.maximum(keep, floor)
        keep *= (pv > 0.5)
        ww = ww * keep
    return ww


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls", "M1_v3_mh_irls_ctx_p0p1_best.pt"))
    ap.add_argument("--thrs", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "w_thr_scan.json"))
    args = ap.parse_args()
    thrs = [float(x) for x in args.thrs.split(",") if x.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    ds = CuratedBaleDataset(os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"),
                            split="test", augment=False, is_real=True, enable_geo_aug=False, seed=42)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
                        collate_fn=collate_curated_batch, pin_memory=True)

    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": os.path.relpath(args.ckpt, PROJECT_ROOT),
              "thrs": thrs, "results": {}}
    for thr in thrs:
        t0 = time.time()
        rows = collect(loader, model, device, thr)
        reg = [r for r in rows if "_valid" not in r]
        val_rows = [r for r in rows if r.get("_valid")]
        val_probs = np.concatenate([r["probs"] for r in val_rows])
        val_gts = np.concatenate([r["gts"] for r in val_rows])

        ang, zabs, zsig, bp50, alphas = [], [], [], [], []
        ws_, wl_ = [], []
        kept_frac, kept_out_frac, drop_body_frac = [], [], []
        bb, gg = [], []
        for r in reg:
            vi = r["valid"]
            w1 = r["w"]
            ang.append(r["ang"]); dz = r["dz"]
            zabs.append(abs(dz)); zsig.append(dz); bp50.append(r["bp"]); alphas.append(r["alpha"])
            body, bg = r["body"], r["out"]
            if body.sum() > 0 and bg.sum() > 0:
                y = np.concatenate([np.ones(int(body.sum())), np.zeros(int(bg.sum()))]).astype(int)
                ws_.append(np.concatenate([w1[body], w1[bg]])); wl_.append(y)
            kept_frac.append((w1[vi] > 1e-8).sum() / max(1, vi.sum()))
            if bg.sum() > 0:
                kept_out_frac.append((w1[bg] > 1e-8).sum() / bg.sum())
            if body.sum() > 0:
                drop_body_frac.append((w1[body] <= 1e-8).sum() / body.sum())
            if r.get("wb", np.nan) == r.get("wb", np.nan) and r.get("wo", np.nan) == r.get("wo", np.nan) and bg.sum() > 0 and body.sum() > 0:
                (bb if r["wo"] > r["wb"] else gg).append((r["ang"], abs(dz)))
        ang = np.array(ang); zabs = np.array(zabs); zsig = np.array(zsig)
        bp50 = np.array(bp50, dtype=float); alphas = np.array(alphas)
        ok = ~np.isnan(bp50)
        out = compute_metrics(ang, zabs, zsig, bp50[ok], val_gts, val_probs, alphas, 1)
        if ws_:
            allsc = np.concatenate(ws_); ally = np.concatenate(wl_)
            out["pt_weight_auroc"] = round(float(roc_auc_score(ally, allsc)), 4)
            out["body_w_mean"] = round(float(allsc[ally == 1].mean()), 4)
            out["nonbody_w_mean"] = round(float(allsc[ally == 0].mean()), 4)
        out["kept_point_frac"] = round(float(np.mean(kept_frac)), 4)
        out["kept_outlier_frac"] = round(float(np.mean(kept_out_frac)), 4)
        out["dropped_body_frac"] = round(float(np.mean(drop_body_frac)), 4)
        bb = np.array(bb); gg = np.array(gg)
        out["bad_group"] = {"n": int(len(bb)), "ang_mean": round(float(bb[:, 0].mean()), 3),
                            "ang_p95": round(float(np.percentile(bb[:, 0], 95)), 3),
                            "z_mae": round(float(bb[:, 1].mean()), 2)} if len(bb) else None
        out["good_group"] = {"n": int(len(gg)), "ang_mean": round(float(gg[:, 0].mean()), 3),
                             "ang_p95": round(float(np.percentile(gg[:, 0], 95)), 3),
                             "z_mae": round(float(gg[:, 1].mean()), 2)} if len(gg) else None
        report["results"][str(thr)] = out
        print(f"thr={thr:>4.2f} | ang={out['ang_mean_deg']:.2f} (p50={out['ang_p50_deg']:.2f} p95={out['ang_p95_deg']:.2f} <3d={out['ang_lt_3deg_pct']:.1f}%)"
              f" | z={out['z_mae_mm']:.2f}mm | bp50={out['body_p50_mm']:.1f} | f1={out['valid_f1']} auroc={out['valid_auroc']}"
              f" | pt_w={out.get('pt_weight_auroc')} body_w={out.get('body_w_mean')} nonbody_w={out.get('nonbody_w_mean')}"
              f" | kept={out['kept_point_frac']:.2f} kept_out={out['kept_outlier_frac']:.2f} drop_body={out['dropped_body_frac']:.2f}"
              f" | bad: {out.get('bad_group')} good: {out.get('good_group')} | {time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
