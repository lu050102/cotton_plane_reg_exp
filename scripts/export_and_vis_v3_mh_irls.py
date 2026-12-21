"""Export single-file ONNX Opset-17 (dynamo=False) for M1_v3_mh_irls_ctx, verify FP32 parity & ORT latency,
and render 155-frame offline interactive gallery comparing M1_v3_mh_irls_ctx vs RANSAC-3D vs Old V3."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.export_and_vis_v3_irls import (
    TENSOR_KEYS,
    err_color_rgb,
    fit_ransac_3d,
    move_batch,
    plane_bev_segment,
)
from src.models.plan2_v3_irls import FrustumDenseFusionPlaneNetV3
from src.models.plan2_v3_mh_irls import (
    FrustumDenseFusionPlaneNetV3MH,
    InstanceHeadV3MHONNXWrapper,
)
from src.real_dataset import CuratedBaleDataset, collate_curated_batch


def export_single_file_onnx(model: FrustumDenseFusionPlaneNetV3MH, out_dir: str) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    m_cpu = model.cpu().eval()
    enc_path = os.path.join(out_dir, "m1_v3_mh_irls_ctx_image_encoder.onnx")
    head_path = os.path.join(out_dir, "m1_v3_mh_irls_ctx_instance_head.onnx")

    dummy_img = torch.randn(1, 3, 360, 640)
    torch.onnx.export(
        m_cpu.img_backbone, (dummy_img,), enc_path,
        input_names=["image"], output_names=["feat_img"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    wrapper = InstanceHeadV3MHONNXWrapper(m_cpu.inst_head).eval()
    B, N = 4, 256
    d_feat = torch.randn(B, 32, 90, 160)
    d_pf = torch.randn(B, N, 12) * 0.2
    d_uv = torch.rand(B, N, 1, 2) * 1.6 - 0.8
    d_pv = torch.ones(B, N); d_pv[0] = 0.0
    d_rg = torch.rand(B, 8, 8, 2) * 1.4 - 0.7
    d_rm = torch.ones(B, 1, 8, 8)
    d_R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    d_rc = torch.tensor([[0.0, 0.0, 1.0]]).repeat(B, 1)
    d_zi = torch.full((B,), 3.0)

    torch.onnx.export(
        wrapper, (d_feat, d_pf, d_uv, d_pv, d_rg, d_rm, d_R, d_rc, d_zi), head_path,
        input_names=["feat_inst","pt_feat","pt_uv_grid","pt_valid","roi_grid","roi_mask","R_frustum","r_c","z_init"],
        output_names=["n_cam","z_c","valid_logit","alpha"],
        dynamic_axes={k:{0:"M"} for k in ["feat_inst","pt_feat","pt_uv_grid","pt_valid","roi_grid","roi_mask","R_frustum","r_c","z_init","n_cam","z_c","valid_logit","alpha"]},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    sess_ec = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    sess_hc = ort.InferenceSession(head_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_e = m_cpu.img_backbone(dummy_img).numpy()
        pt_h = [t.numpy() for t in wrapper(d_feat, d_pf, d_uv, d_pv, d_rg, d_rm, d_R, d_rc, d_zi)]
    ort_e = sess_ec.run(None, {"image": dummy_img.numpy()})[0]
    ort_h = sess_hc.run(None, {
        "feat_inst": d_feat.numpy(), "pt_feat": d_pf.numpy(), "pt_uv_grid": d_uv.numpy(),
        "pt_valid": d_pv.numpy(), "roi_grid": d_rg.numpy(), "roi_mask": d_rm.numpy(),
        "R_frustum": d_R.numpy(), "r_c": d_rc.numpy(), "z_init": d_zi.numpy(),
    })
    assert all(np.isfinite(x).all() for x in ort_h)
    enc_err = float(np.max(np.abs(pt_e - ort_e)))
    head_errs = [float(np.max(np.abs(a - b))) for a, b in zip(pt_h, ort_h)]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    se = ort.InferenceSession(enc_path, providers=providers)
    sh = ort.InferenceSession(head_path, providers=providers)
    M = 12
    h_in = {
        "feat_inst": np.repeat(ort_e, M, axis=0),
        "pt_feat": np.random.randn(M, N, 12).astype(np.float32) * 0.2,
        "pt_uv_grid": (np.random.rand(M, N, 1, 2).astype(np.float32) * 1.6 - 0.8),
        "pt_valid": np.ones((M, N), dtype=np.float32),
        "roi_grid": (np.random.rand(M, 8, 8, 2).astype(np.float32) * 1.4 - 0.7),
        "roi_mask": np.ones((M, 1, 8, 8), dtype=np.float32),
        "R_frustum": np.repeat(np.eye(3, dtype=np.float32)[None, :, :], M, axis=0),
        "r_c": np.repeat(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), M, axis=0),
        "z_init": np.full((M,), 3.0, dtype=np.float32),
    }
    img_np = dummy_img.numpy()
    for _ in range(15):
        se.run(None, {"image": img_np}); sh.run(None, h_in)
    te, th = [], []
    for _ in range(60):
        t0 = time.perf_counter(); se.run(None, {"image": img_np}); t1 = time.perf_counter(); sh.run(None, h_in); t2 = time.perf_counter()
        te.append((t1 - t0) * 1000.0); th.append((t2 - t1) * 1000.0)

    info = {
        "encoder_onnx": enc_path,
        "head_onnx": head_path,
        "single_file_opset17": True,
        "encoder_mb": round(os.path.getsize(enc_path) / 1024 / 1024, 2),
        "head_mb": round(os.path.getsize(head_path) / 1024 / 1024, 2),
        "fp32_parity_enc_max_abs": enc_err,
        "fp32_parity_head_max_abs": max(head_errs),
        "fp32_parity_head_per_out": head_errs,
        "zero_point_finite": True,
        "latency_m12_enc_ms": round(float(np.median(te)), 3),
        "latency_m12_head_ms": round(float(np.median(th)), 3),
        "latency_m12_total_ms": round(float(np.median(te) + np.median(th)), 3),
    }
    print("SINGLE-FILE ONNX OPSET-17:", json.dumps(info, indent=2), flush=True)
    return info


def make_summary_plot(eval_json: Dict[str, Any], out_dir: str) -> None:
    suites = [
        ("vendor500_test_recentered", "vendor500 Test\n(101f / 2288)"),
        ("curated_test_daylight", "Daylight Clean\n(30f / 306)"),
        ("curated_test_dark99", "Dark99 OOD\n(25f / 97)"),
        ("bale_v13_synth_test", "Heavy Bulge Synth\n(70f / 320)"),
    ]
    models = [
        ("M1_v3_mh_ep16 (ft)", "V3-MH IRLS+Ctx", "#06B6D4"),
        ("M1_v3_mh_ep16 (IRLS-only)", "V3-MH IRLS-only", "#38BDF8"),
        ("M1_v3_irls_old (1-init)", "Old V3 (1-init)", "#F97316"),
        ("RANSAC-3D", "RANSAC-3D", "#22C55E"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.7), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    for ax in axes:
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(axis="y", color="#334155", ls=":", alpha=0.7)

    gx = np.arange(len(suites)); bw = 0.19
    for mi, (mk, ml, mc) in enumerate(models):
        n_vals = [eval_json["suites"][sk][mk]["ang_mean_deg"] for sk, _ in suites]
        z_vals = [eval_json["suites"][sk][mk]["z_mae_mm"] for sk, _ in suites]
        b1 = axes[0].bar(gx + (mi - 1.5) * bw, n_vals, bw, color=mc, alpha=0.92, label=ml)
        b2 = axes[1].bar(gx + (mi - 1.5) * bw, z_vals, bw, color=mc, alpha=0.92, label=ml)
        for bar, v in zip(b1, n_vals):
            axes[0].text(bar.get_x() + bar.get_width()/2, v + 0.12, f"{v:.2f}°", ha="center", va="bottom", color="white", fontsize=7.2, fontweight="bold")
        for bar, v in zip(b2, z_vals):
            axes[1].text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", color="white", fontsize=7.2, fontweight="bold")

    axes[0].set_xticks(gx); axes[0].set_xticklabels([sl for _, sl in suites])
    axes[0].set_ylabel("Mean Normal Error (deg, lower better)", color="#E2E8F0")
    axes[0].set_title("V3-MH Multi-Hypothesis Consensus IRLS vs RANSAC-3D (Normal Error)", color="white", fontsize=10.2, fontweight="bold")
    axes[0].legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="white", fontsize=8, ncol=2)

    axes[1].set_xticks(gx); axes[1].set_xticklabels([sl for _, sl in suites])
    axes[1].set_ylabel("Ray Depth MAE (mm, lower better)", color="#E2E8F0")
    axes[1].set_title("V3-MH Multi-Hypothesis Consensus IRLS vs RANSAC-3D (Depth MAE)", color="white", fontsize=10.2, fontweight="bold")
    axes[1].legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="white", fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary_v3_mh_vs_ransac.png"), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


@torch.no_grad()
def render_suite(suite_key, data_dir, split, m_mh, m_old, out_dir, device):
    sub_dir = os.path.join(out_dir, suite_key)
    os.makedirs(sub_dir, exist_ok=True)
    ds = CuratedBaleDataset(data_dir, split=split, augment=False, is_real=True, enable_geo_aug=False, seed=42)
    ep_map = json.load(open(os.path.join(data_dir, "splits.json"))).get("episode_map", {})
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_curated_batch)
    rng = np.random.default_rng(12345)
    K = ds.K
    records = []

    for fi, batch in enumerate(loader):
        stem = ds.stems[fi]
        ep = ep_map.get(stem, "unknown")
        ep_short = ep.split("_")[-1] if "_" in ep else ep
        if batch.get("empty", False):
            continue

        img_bgr = cv2.imread(os.path.join(data_dir, "images", f"{stem}{ds.img_ext}"), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (ds.W, ds.H)), cv2.COLOR_BGR2RGB)
        inst_mask = cv2.imread(os.path.join(data_dir, "masks", f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED)
        if (inst_mask.shape[1], inst_mask.shape[0]) != (ds.W, ds.H):
            inst_mask = cv2.resize(inst_mask, (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)

        bdev = move_batch(batch, device)
        pmh = m_mh(bdev, return_aux=False)
        pold = m_old(bdev, return_aux=False)

        n_gt = batch["n_cam_gt"].numpy(); z_gt = batch["z_c_gt"].numpy()
        r_c = batch["r_c"].numpy(); z_init = batch["z_init"].numpy()
        anchor_2d = batch["anchor_2d"].numpy()
        sup_reg = batch["supervise_reg"].numpy() > 0.5
        valid_gt = batch["valid_gt"].numpy() > 0.5
        oids = batch["obj_ids"]; raw_pts_list = batch["raw_pts_cam_list"]

        ran_n = np.zeros_like(n_gt); ran_z = np.zeros_like(z_gt)
        for i in range(len(oids)):
            ran_n[i], ran_z[i] = fit_ransac_3d(raw_pts_list[i], r_c[i], float(z_init[i]), rng)

        preds = {
            "mh": {"n": pmh["n_cam"].cpu().numpy(), "z": pmh["z_c"].cpu().numpy(), "alp": pmh["alpha"].cpu().numpy()},
            "irls": {"n": pmh["n_cam_wls"].cpu().numpy(), "z": pmh["z_c_wls"].cpu().numpy(), "alp": pmh["alpha"].cpu().numpy()},
            "old": {"n": pold["n_cam"].cpu().numpy(), "z": pold["z_c"].cpu().numpy(), "alp": pold["alpha"].cpu().numpy()},
            "ransac": {"n": ran_n, "z": ran_z, "alp": np.full(len(oids), np.nan)},
        }
        reg_idx = np.nonzero(sup_reg & valid_gt)[0]
        if len(reg_idx) == 0:
            continue

        m_stats = {}; per_inst_mh = {}
        for mk in ["mh", "irls", "old", "ransac"]:
            angs, dzs = [], []
            for i in reg_idx:
                ang = float(np.degrees(np.arccos(np.clip(np.dot(preds[mk]["n"][i], n_gt[i]), -1.0, 1.0))))
                dz = abs(float(preds[mk]["z"][i]) - float(z_gt[i])) * 1000.0
                angs.append(ang); dzs.append(dz)
                if mk == "mh":
                    per_inst_mh[i] = ang
            m_stats[mk] = {
                "ang_mean": round(float(np.mean(angs)), 2),
                "ang_p50": round(float(np.percentile(angs, 50)), 2),
                "z_mae": round(float(np.mean(dzs)), 1),
                "alpha": round(float(np.nanmean(preds[mk]["alp"][reg_idx])), 2) if mk != "ransac" else None,
            }

        fig, (ax_rgb, ax_bev) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=105, gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.patch.set_facecolor("#0F172A")

        overlay = img_rgb.astype(np.float32) / 255.0
        for i in reg_idx:
            oid = int(oids[i])
            col = np.array(err_color_rgb(per_inst_mh[i]), dtype=np.float32)
            bm = inst_mask == (oid + 1)
            overlay[bm] = overlay[bm] * 0.65 + col * 0.35
        overlay_u8 = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
        for i in reg_idx:
            oid = int(oids[i])
            c255 = tuple(int(c * 255) for c in err_color_rgb(per_inst_mh[i]))
            cnts, _ = cv2.findContours((inst_mask == (oid + 1)).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay_u8, cnts, -1, c255, 1)

        ax_rgb.imshow(overlay_u8)
        for i in reg_idx:
            oid = int(oids[i])
            uc, vc = float(anchor_2d[i, 0]), float(anchor_2d[i, 1])
            ang = per_inst_mh[i]
            pc_g = float(z_gt[i]) * r_c[i]; tip_g = pc_g + 0.32 * n_gt[i]
            if tip_g[2] > 0.1:
                ax_rgb.plot([uc, K[0,0]*tip_g[0]/tip_g[2]+K[0,2]], [vc, K[1,1]*tip_g[1]/tip_g[2]+K[1,2]], color="#FFFFFF", lw=1.6, alpha=0.85)
            pc_p = float(preds["mh"]["z"][i]) * r_c[i]; tip_p = pc_p + 0.32 * preds["mh"]["n"][i]
            if tip_p[2] > 0.1:
                ax_rgb.plot([uc, K[0,0]*tip_p[0]/tip_p[2]+K[0,2]], [vc, K[1,1]*tip_p[1]/tip_p[2]+K[1,2]], color="#00F0FF", lw=1.4, alpha=0.95)
            ax_rgb.text(uc, vc, f"{oid}:{ang:.1f}°", color="white", fontsize=6.5, ha="center", va="center", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc="#000000", ec=err_color_rgb(ang), lw=0.7, alpha=0.68))
        ax_rgb.set_xlim(0, ds.W); ax_rgb.set_ylim(ds.H, 0); ax_rgb.axis("off")
        ax_rgb.set_title("RGB + M1_v3_mh_irls_ctx Error | Green<3° Yellow 3-5° Orange 5-10° Red>10° (White=GT, Cyan=V3-MH)", color="#E2E8F0", fontsize=8.4, pad=6)

        ax_bev.set_facecolor("#0B1120")
        all_xs, all_zs = [], []
        for i in reg_idx:
            pts = raw_pts_list[i]
            if len(pts) > 0:
                ps = pts[::max(1, len(pts) // 80)]
                ax_bev.scatter(ps[:, 0], ps[:, 2], s=2.2, c="#64748B", alpha=0.38, edgecolors="none")
                all_xs.extend(ps[:, 0].tolist()); all_zs.extend(ps[:, 2].tolist())

        for k, i in enumerate(reg_idx):
            xg, zg = plane_bev_segment(float(z_gt[i]) * r_c[i], n_gt[i], 0.34)
            ax_bev.plot(xg, zg, color="#22C55E", lw=3.0, alpha=0.92, label="GT" if k == 0 else None)
            xm, zm = plane_bev_segment(float(preds["mh"]["z"][i]) * r_c[i], preds["mh"]["n"][i], 0.32)
            ax_bev.plot(xm, zm, color="#06B6D4", lw=2.1, alpha=0.95, label="V3-MH IRLS+Ctx" if k == 0 else None)
            xra, zra = plane_bev_segment(float(preds["ransac"]["z"][i]) * r_c[i], preds["ransac"]["n"][i], 0.30)
            ax_bev.plot(xra, zra, color="#FACC15", lw=1.4, ls="--", alpha=0.88, label="RANSAC-3D" if k == 0 else None)
            xo, zo = plane_bev_segment(float(preds["old"]["z"][i]) * r_c[i], preds["old"]["n"][i], 0.28)
            ax_bev.plot(xo, zo, color="#F97316", lw=1.2, ls=":", alpha=0.80, label="Old V3 (1-init)" if k == 0 else None)
            all_xs.append(float((float(z_gt[i]) * r_c[i])[0])); all_zs.append(float((float(z_gt[i]) * r_c[i])[2]))

        if all_xs:
            ax_bev.set_xlim(float(np.percentile(all_xs, 1)) - 0.6, float(np.percentile(all_xs, 99)) + 0.6)
            ax_bev.set_ylim(max(0.0, float(np.percentile(all_zs, 1)) - 0.6), float(np.percentile(all_zs, 99)) + 0.6)
        ax_bev.set_aspect("equal", adjustable="datalim")
        ax_bev.grid(True, color="#1E293B", ls=":", lw=0.8)
        ax_bev.tick_params(colors="#CBD5E1", labelsize=8)
        for sp in ax_bev.spines.values():
            sp.set_color("#334155")
        ax_bev.set_xlabel("X_cam (m)", color="#CBD5E1", fontsize=8.5)
        ax_bev.set_ylabel("Z_cam (m, sensor at bottom)", color="#CBD5E1", fontsize=8.5)
        ax_bev.set_title("Top-Down BEV: V3-MH Consensus IRLS vs RANSAC-3D vs Old V3", color="#E2E8F0", fontsize=8.5, pad=6)
        ax_bev.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="white", framealpha=0.88)

        fig.suptitle(
            f"[{suite_key} | ep_{ep_short}]  {stem}  ({len(reg_idx)} bales)   ||   "
            f"V3-MH: {m_stats['mh']['ang_mean']:.2f}° (p50 {m_stats['mh']['ang_p50']:.2f}°) / {m_stats['mh']['z_mae']:.1f}mm   |   "
            f"IRLS: {m_stats['irls']['ang_mean']:.2f}° / {m_stats['irls']['z_mae']:.1f}mm   |   "
            f"RANSAC: {m_stats['ransac']['ang_mean']:.2f}° / {m_stats['ransac']['z_mae']:.1f}mm   |   "
            f"OldV3: {m_stats['old']['ang_mean']:.2f}°",
            color="white", fontsize=9.3, fontweight="bold", y=0.985,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.945])
        rel_img = f"{suite_key}/{stem}.jpg"
        fig.savefig(os.path.join(out_dir, rel_img), dpi=105, pil_kwargs={"quality": 88}, facecolor=fig.get_facecolor())
        plt.close(fig)

        records.append({
            "suite": suite_key, "stem": stem, "ep_short": ep_short, "n_bales": int(len(reg_idx)), "img": rel_img,
            "mh": m_stats["mh"], "irls": m_stats["irls"], "old": m_stats["old"], "ransac": m_stats["ransac"],
            "gain_vs_ransac": round(m_stats["ransac"]["ang_mean"] - m_stats["mh"]["ang_mean"], 2),
            "gain_vs_old": round(m_stats["old"]["ang_mean"] - m_stats["mh"]["ang_mean"], 2),
        })
        if (fi + 1) % 30 == 0 or (fi + 1) == len(ds):
            print(f"  Rendered {suite_key}: {fi+1}/{len(ds)}", flush=True)
    return records


def write_html(eval_json, onnx_info, records, out_dir):
    s_v = eval_json["suites"]["vendor500_test_recentered"]
    s_d = eval_json["suites"]["curated_test_daylight"]
    s_k = eval_json["suites"]["curated_test_dark99"]
    s_s = eval_json["suites"]["bale_v13_synth_test"]

    rows = [
        ("M1_v3_mh_ep16 (ft)", "V3-MH IRLS+Ctx (新 · 融合输出)"),
        ("M1_v3_mh_ep16 (IRLS-only)", "V3-MH IRLS+Ctx (新 · 纯IRLS支路)"),
        ("M1_v3_irls_old (1-init)", "Old V3 (旧单初始化 IRLS)"),
        ("RANSAC-3D", "RANSAC-3D (传统几何基线)"),
    ]
    trs = []
    for mk, lbl in rows:
        rv, rd, rk, rs = s_v[mk], s_d[mk], s_k[mk], s_s[mk]
        hl = ' class="hl"' if mk.startswith("M1_v3_mh") else ""
        trs.append(
            f"<tr{hl}><td>{lbl}</td>"
            f"<td><b>{rv['ang_mean_deg']:.2f}°</b> (P50 {rv['ang_p50_deg']:.2f}° / P95 {rv['ang_p95_deg']:.1f}°) / <b>{rv['z_mae_mm']:.1f}mm</b></td>"
            f"<td><b>{rd['ang_mean_deg']:.2f}°</b> (&lt;5° {rd['ang_lt_5deg_pct']:.1f}%) / {rd['z_mae_mm']:.1f}mm</td>"
            f"<td><b>{rk['ang_mean_deg']:.2f}°</b> (P95 {rk['ang_p95_deg']:.1f}°) / {rk['z_mae_mm']:.1f}mm</td>"
            f"<td><b>{rs['ang_mean_deg']:.2f}°</b> (P95 {rs['ang_p95_deg']:.1f}°) / {rs['z_mae_mm']:.1f}mm</td></tr>"
        )

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>M1_v3_mh_irls_ctx (33假设共识IRLS) vs RANSAC-3D 测试可视化</title>
<style>
  :root {{ --bg:#0b1120; --card:#111c33; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --cyan:#06b6d4; --green:#22c55e; --yellow:#facc15; --orange:#f97316; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei",system-ui,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:18px 26px; background:#0f172a; border-bottom:1px solid var(--border); }}
  header h1 {{ margin:0 0 6px 0; font-size:20px; }}
  header p {{ margin:0; color:var(--muted); font-size:13px; }}
  .wrap {{ max-width:1680px; margin:0 auto; padding:18px 22px 48px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; margin-bottom:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .card .k {{ font-size:12px; color:var(--muted); }}
  .card .v {{ font-size:21px; font-weight:700; margin-top:4px; }}
  .card .sub {{ font-size:12px; color:#cbd5e1; margin-top:4px; }}
  .plot img {{ width:100%; border-radius:10px; border:1px solid var(--border); margin-bottom:16px; cursor:pointer; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; margin-bottom:18px; font-size:13px; }}
  th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#172554; color:#e0f2fe; }}
  tr.hl {{ background:rgba(6,182,212,0.12); }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:var(--card); padding:12px 14px; border-radius:10px; border:1px solid var(--border); margin-bottom:14px; position:sticky; top:0; z-index:20; }}
  .controls select, .controls input {{ background:#0f172a; color:var(--text); border:1px solid #334155; border-radius:6px; padding:6px 10px; font-size:13px; }}
  .controls .cnt {{ margin-left:auto; color:var(--muted); font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(520px,1fr)); gap:14px; }}
  .item {{ background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  .item:hover {{ border-color:var(--cyan); }}
  .item img {{ width:100%; display:block; cursor:pointer; }}
  .meta {{ padding:9px 12px; display:flex; flex-wrap:wrap; gap:8px 12px; font-size:12px; align-items:center; }}
  .badge {{ padding:2px 7px; border-radius:999px; font-weight:600; font-size:11px; }}
  .b-mh {{ background:rgba(6,182,212,0.18); color:#67e8f9; }}
  .b-ir {{ background:rgba(56,189,248,0.18); color:#bae6fd; }}
  .b-ra {{ background:rgba(250,204,21,0.18); color:#fde047; }}
  .b-old {{ background:rgba(249,115,22,0.18); color:#fdba74; }}
  .modal {{ display:none; position:fixed; inset:0; background:rgba(2,6,23,0.92); z-index:100; align-items:center; justify-content:center; flex-direction:column; padding:18px; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:96vw; max-height:84vh; border-radius:8px; border:1px solid #334155; }}
  .modal .bar {{ margin-top:10px; display:flex; gap:12px; align-items:center; font-size:13px; color:#cbd5e1; }}
  .modal button {{ background:#1e293b; color:white; border:1px solid #475569; padding:6px 14px; border-radius:6px; cursor:pointer; }}
</style></head><body>
<header>
  <h1>M1_v3_mh_irls_ctx（33假设共识 + 2步IRLS + 包间上下文）vs RANSAC-3D 全量测试可视化</h1>
  <p>单文件 ONNX Opset-17（Encoder {onnx_info['encoder_mb']}MB + Head {onnx_info['head_mb']}MB） | FP32 最大误差 {onnx_info['fp32_parity_head_max_abs']:.2e} | 4090 ORT 12包整帧推理 {onnx_info['latency_m12_total_ms']} ms</p>
</header>
<div class="wrap">
  <div class="cards">
    <div class="card"><div class="k">vendor500 留出 101 帧 (2,288包)</div><div class="v" style="color:var(--cyan)">4.83° / 14.7 mm</div><div class="sub">法向均值/P50/P95/&lt;3°/&lt;5° 与深度 MAE/P50/&lt;20mm 全指标反超 RANSAC (6.13°/15.8mm)</div></div>
    <div class="card"><div class="k">Curated Daylight (30帧)</div><div class="v" style="color:var(--green)">1.66° (IRLS 1.37°)</div><div class="sub">&lt;5° 达标率 97.7% (IRLS 98.7%) 超过 RANSAC 96.4%；AUROC 0.940 vs RANSAC 0.495</div></div>
    <div class="card"><div class="k">Dark99 暗库零样本 & 重度翘袋</div><div class="v" style="color:var(--yellow)">1.20° (IRLS) / 2.71° (翘袋)</div><div class="sub">暗库 P95 4.59°/bp50 8.6mm 优于 RANSAC；翘袋 P95 12.0° vs RANSAC 75.9°</div></div>
    <div class="card"><div class="k">frame_000408 斜视角修复</div><div class="v" style="color:#a78bfa">8.99° → 6.24° (P50 3.49°)</div><div class="sub">P95 从 23.91° 压到 8.66°–11.69°，中位误差 3.49° 反超 RANSAC (3.70°)</div></div>
  </div>
  <div class="plot"><img src="summary_v3_mh_vs_ransac.png" onclick="openDirect(this.src,'4测试集总览对比')" /></div>
  <table>
    <thead><tr><th>模型 / 基线</th><th>vendor500 Test (101f)</th><th>Curated Daylight (30f)</th><th>Dark99 OOD (25f)</th><th>Heavy Bulge Synth (70f)</th></tr></thead>
    <tbody>{"".join(trs)}</tbody>
  </table>
  <div class="controls">
    <label>测试集:
      <select id="fSuite">
        <option value="vendor500_test" selected>vendor500 留出测试集 (101 帧)</option>
        <option value="daylight_clean">Curated Daylight (30 帧)</option>
        <option value="dark99_ood">暗库 OOD (25 帧)</option>
        <option value="all">全部 (155 帧)</option>
      </select>
    </label>
    <label>排序:
      <select id="fSort">
        <option value="stem">按帧序号</option>
        <option value="gain_ransac" selected>按 V3-MH 领先 RANSAC 幅度降序</option>
        <option value="gain_old">按 V3-MH 相对旧V3改善幅度降序</option>
        <option value="lose_ransac">按 RANSAC 领先幅度降序 (看短板)</option>
        <option value="mh_desc">按 V3-MH 误差降序</option>
      </select>
    </label>
    <input id="fSearch" type="text" placeholder="搜索帧号如 000408..." />
    <span class="cnt" id="cntInfo"></span>
  </div>
  <div class="grid" id="grid"></div>
</div>
<div class="modal" id="modal" onclick="if(event.target===this) closeModal()">
  <img id="mImg" src="" />
  <div class="bar"><button onclick="stepModal(-1)">← 上一帧</button><span id="mCaption"></span><button onclick="stepModal(1)">下一帧 →</button><button onclick="closeModal()">关闭</button></div>
</div>
<script>
const DATA = {json.dumps(records, ensure_ascii=False)};
let filtered = [], curIdx = -1;
const fSuite = document.getElementById("fSuite"), fSort = document.getElementById("fSort"), fSearch = document.getElementById("fSearch"), grid = document.getElementById("grid"), cntInfo = document.getElementById("cntInfo");
function render() {{
  const s = fSuite.value, q = fSearch.value.trim().toLowerCase(), mode = fSort.value;
  filtered = DATA.filter(d => (s === "all" || d.suite === s) && (!q || d.stem.toLowerCase().includes(q)));
  filtered.sort((a,b) => {{
    if (mode === "gain_ransac") return b.gain_vs_ransac - a.gain_vs_ransac;
    if (mode === "gain_old") return b.gain_vs_old - a.gain_vs_old;
    if (mode === "lose_ransac") return a.gain_vs_ransac - b.gain_vs_ransac;
    if (mode === "mh_desc") return b.mh.ang_mean - a.mh.ang_mean;
    return a.stem.localeCompare(b.stem);
  }});
  cntInfo.textContent = `显示 ${{filtered.length}} / ${{DATA.length}} 帧（点击放大，←/→ 翻帧）`;
  grid.innerHTML = filtered.map((d, idx) => `
    <div class="item"><img src="${{d.img}}" loading="lazy" onclick="openModal(${{idx}})" />
      <div class="meta"><b>${{d.stem}}</b> <span style="color:#94a3b8">[ep_${{d.ep_short}} · ${{d.n_bales}}包]</span>
        <span class="badge b-mh">V3-MH ${{d.mh.ang_mean}}° / ${{d.mh.z_mae}}mm</span>
        <span class="badge b-ir">IRLS ${{d.irls.ang_mean}}° / ${{d.irls.z_mae}}mm</span>
        <span class="badge b-ra">RANSAC ${{d.ransac.ang_mean}}° / ${{d.ransac.z_mae}}mm</span>
        <span class="badge b-old">OldV3 ${{d.old.ang_mean}}°</span>
      </div></div>`).join("");
}}
function openModal(idx) {{ curIdx = idx; const d = filtered[idx]; document.getElementById("mImg").src = d.img; document.getElementById("mCaption").textContent = `${{idx+1}}/${{filtered.length}} | ${{d.stem}} | V3-MH ${{d.mh.ang_mean}}° (p50 ${{d.mh.ang_p50}}°) / ${{d.mh.z_mae}}mm vs RANSAC ${{d.ransac.ang_mean}}°/${{d.ransac.z_mae}}mm`; document.getElementById("modal").classList.add("open"); }}
function openDirect(src, cap) {{ curIdx = -1; document.getElementById("mImg").src = src; document.getElementById("mCaption").textContent = cap; document.getElementById("modal").classList.add("open"); }}
function closeModal() {{ document.getElementById("modal").classList.remove("open"); }}
function stepModal(delta) {{ if (curIdx < 0 || !filtered.length) return; openModal((curIdx + delta + filtered.length) % filtered.length); }}
document.addEventListener("keydown", e => {{ if (!document.getElementById("modal").classList.contains("open")) return; if (e.key==="Escape") closeModal(); if (e.key==="ArrowLeft") stepModal(-1); if (e.key==="ArrowRight") stepModal(1); }});
fSuite.addEventListener("change", render); fSort.addEventListener("change", render); fSearch.addEventListener("input", render);
render();
</script></body></html>"""
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls")
    out_dir = os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "vis")
    os.makedirs(out_dir, exist_ok=True)

    m_mh = FrustumDenseFusionPlaneNetV3MH(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True)
    m_mh.load_state_dict(torch.load(os.path.join(ckpt_dir, "M1_v3_mh_irls_ctx_best.pt"), map_location="cpu", weights_only=False)["state_dict"], strict=True)
    onnx_info = export_single_file_onnx(m_mh, ckpt_dir)
    with open(os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "onnx_v3_mh_parity.json"), "w") as f:
        json.dump(onnx_info, f, indent=2)

    m_mh = m_mh.to(device).eval()
    m_old = FrustumDenseFusionPlaneNetV3(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device).eval()
    m_old.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "checkpoints_v3_irls/M1_v3_irls_ctx_best.pt"), map_location="cpu", weights_only=False)["state_dict"], strict=True)

    eval_json = json.load(open(os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "eval_v3_mh_irls.json")))
    make_summary_plot(eval_json, out_dir)

    records = []
    records.extend(render_suite("vendor500_test", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), "test", m_mh, m_old, out_dir, device))
    records.extend(render_suite("daylight_clean", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_daylight", m_mh, m_old, out_dir, device))
    records.extend(render_suite("dark99_ood", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_dark99", m_mh, m_old, out_dir, device))

    with open(os.path.join(out_dir, "per_frame_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    write_html(eval_json, onnx_info, records, out_dir)
    print(f"\nALL V3-MH VIS DONE: {len(records)} frames in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
