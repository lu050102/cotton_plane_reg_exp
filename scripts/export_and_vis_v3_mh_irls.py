"""Export single-file ONNX Opset-17 (dynamo=False) for M1_v3_mh_irls_ctx, verify FP32 parity & latency,
and render an offline interactive HTML visual gallery across all available test suites."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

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
    err_color_rgb,
    fit_ransac_3d,
    move_batch,
    plane_bev_segment,
)
from src.models.plan2_v3_mh_irls import (
    FrustumDenseFusionPlaneNetV3MH,
    InstanceHeadV3MHONNXWrapper,
)
from src.real_dataset import CuratedBaleDataset, collate_curated_batch


def export_single_file_onnx(model: FrustumDenseFusionPlaneNetV3MH, out_dir: str, file_prefix: str = "m1_v3_mh_irls_ctx") -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    m_cpu = model.cpu().eval()
    enc_path = os.path.join(out_dir, f"{file_prefix}_image_encoder.onnx")
    head_path = os.path.join(out_dir, f"{file_prefix}_instance_head.onnx")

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
        input_names=["feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"],
        output_names=["n_cam", "z_c", "valid_logit", "alpha"],
        dynamic_axes={k: {0: "M"} for k in ["feat_inst", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init", "n_cam", "z_c", "valid_logit", "alpha"]},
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
    for _ in range(10):
        se.run(None, {"image": img_np}); sh.run(None, h_in)
    te, th = [], []
    for _ in range(40):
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
        "zero_point_finite": True,
        "latency_m12_total_ms": round(float(np.median(te) + np.median(th)), 3),
    }
    print("SINGLE-FILE ONNX OPSET-17:", json.dumps(info, indent=2), flush=True)
    return info


@torch.no_grad()
def render_suite(suite_key, data_dir, split, m_mh, out_dir, device):
    sub_dir = os.path.join(out_dir, suite_key)
    os.makedirs(sub_dir, exist_ok=True)
    ds = CuratedBaleDataset(data_dir, split=split, augment=False, is_real=True, enable_geo_aug=False, seed=42)
    ep_map = json.load(open(os.path.join(data_dir, "splits.json"), "r", encoding="utf-8")).get("episode_map", {})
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
            "mh": {"n": pmh["n_cam"].cpu().numpy(), "z": pmh["z_c"].cpu().numpy()},
            "irls": {"n": pmh["n_cam_wls"].cpu().numpy(), "z": pmh["z_c_wls"].cpu().numpy()},
            "ransac": {"n": ran_n, "z": ran_z},
        }
        reg_idx = np.nonzero(sup_reg & valid_gt)[0]
        if len(reg_idx) == 0:
            continue

        m_stats = {}; per_inst_mh = {}
        for mk in ("mh", "irls", "ransac"):
            angs, dzs = [], []
            for i in reg_idx:
                ang = float(np.degrees(np.arccos(np.clip(np.dot(preds[mk]["n"][i], n_gt[i]), -1.0, 1.0))))
                dz = abs(float(preds[mk]["z"][i]) - float(z_gt[i])) * 1000.0
                angs.append(ang); dzs.append(dz)
                if mk == "mh":
                    per_inst_mh[i] = ang
            m_stats[mk] = {"ang_mean": round(float(np.mean(angs)), 2), "ang_p50": round(float(np.percentile(angs, 50)), 2), "z_mae": round(float(np.mean(dzs)), 1)}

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
                ax_rgb.plot([uc, K[0, 0]*tip_g[0]/tip_g[2]+K[0, 2]], [vc, K[1, 1]*tip_g[1]/tip_g[2]+K[1, 2]], color="#FFFFFF", lw=1.6, alpha=0.85)
            pc_p = float(preds["mh"]["z"][i]) * r_c[i]; tip_p = pc_p + 0.32 * preds["mh"]["n"][i]
            if tip_p[2] > 0.1:
                ax_rgb.plot([uc, K[0, 0]*tip_p[0]/tip_p[2]+K[0, 2]], [vc, K[1, 1]*tip_p[1]/tip_p[2]+K[1, 2]], color="#00F0FF", lw=1.4, alpha=0.95)
            ax_rgb.text(uc, vc, f"{oid}:{ang:.1f}°", color="white", fontsize=6.5, ha="center", va="center", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc="#000000", ec=err_color_rgb(ang), lw=0.7, alpha=0.68))
        ax_rgb.set_xlim(0, ds.W); ax_rgb.set_ylim(ds.H, 0); ax_rgb.axis("off")
        ax_rgb.set_title("RGB + V3-MH Error | Green<3° Yellow 3-5° Orange 5-10° Red>10° (White=GT, Cyan=V3-MH)", color="#E2E8F0", fontsize=8.4, pad=6)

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
        ax_bev.set_title("Top-Down BEV: V3-MH Consensus IRLS vs RANSAC-3D", color="#E2E8F0", fontsize=8.5, pad=6)
        ax_bev.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="white", framealpha=0.88)

        fig.suptitle(
            f"[{suite_key} | ep_{ep_short}]  {stem}  ({len(reg_idx)} bales)   ||   "
            f"V3-MH: {m_stats['mh']['ang_mean']:.2f}° (p50 {m_stats['mh']['ang_p50']:.2f}°) / {m_stats['mh']['z_mae']:.1f}mm   |   "
            f"IRLS: {m_stats['irls']['ang_mean']:.2f}° / {m_stats['irls']['z_mae']:.1f}mm   |   "
            f"RANSAC: {m_stats['ransac']['ang_mean']:.2f}° / {m_stats['ransac']['z_mae']:.1f}mm",
            color="white", fontsize=9.3, fontweight="bold", y=0.985,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.945])
        rel_img = f"{suite_key}/{stem}.jpg"
        fig.savefig(os.path.join(out_dir, rel_img), dpi=105, pil_kwargs={"quality": 88}, facecolor=fig.get_facecolor())
        plt.close(fig)

        records.append({
            "suite": suite_key, "stem": stem, "ep_short": ep_short, "n_bales": int(len(reg_idx)), "img": rel_img,
            "mh": m_stats["mh"], "irls": m_stats["irls"], "ransac": m_stats["ransac"],
            "gain_vs_ransac": round(m_stats["ransac"]["ang_mean"] - m_stats["mh"]["ang_mean"], 2),
        })
        if (fi + 1) % 25 == 0 or (fi + 1) == len(ds):
            print(f"  Rendered {suite_key}: {fi + 1}/{len(ds)}", flush=True)
    return records


def write_html(onnx_info: Dict[str, Any], records: List[Dict[str, Any]], out_dir: str) -> None:
    suites_avail = sorted({r["suite"] for r in records})
    opts = "".join(f'<option value="{s}">{s}</option>' for s in suites_avail)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>M1_v3_mh_irls_ctx vs RANSAC-3D 测试可视化</title>
<style>
  :root {{ --bg:#0b1120; --card:#111c33; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --cyan:#06b6d4; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei",system-ui,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:18px 26px; background:#0f172a; border-bottom:1px solid var(--border); }}
  header h1 {{ margin:0 0 6px 0; font-size:20px; }}
  header p {{ margin:0; color:var(--muted); font-size:13px; }}
  .wrap {{ max-width:1680px; margin:0 auto; padding:18px 22px 48px; }}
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
  .modal {{ display:none; position:fixed; inset:0; background:rgba(2,6,23,0.92); z-index:100; align-items:center; justify-content:center; flex-direction:column; padding:18px; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:96vw; max-height:84vh; border-radius:8px; border:1px solid #334155; }}
  .modal .bar {{ margin-top:10px; display:flex; gap:12px; align-items:center; font-size:13px; color:#cbd5e1; }}
  .modal button {{ background:#1e293b; color:white; border:1px solid #475569; padding:6px 14px; border-radius:6px; cursor:pointer; }}
</style></head><body>
<header>
  <h1>M1_v3_mh_irls_ctx vs RANSAC-3D 测试可视化</h1>
  <p>单文件 ONNX Opset-17（Encoder {onnx_info['encoder_mb']}MB + Head {onnx_info['head_mb']}MB） | FP32 最大误差 {onnx_info['fp32_parity_head_max_abs']:.2e} | 12包推理耗时 {onnx_info['latency_m12_total_ms']} ms</p>
</header>
<div class="wrap">
  <div class="controls">
    <label>测试集: <select id="fSuite"><option value="all">全部 ({len(records)} 帧)</option>{opts}</select></label>
    <label>排序:
      <select id="fSort">
        <option value="stem">按帧序号</option>
        <option value="gain_ransac" selected>按 V3-MH 领先 RANSAC 幅度降序</option>
        <option value="lose_ransac">按 RANSAC 领先幅度降序 (看短板)</option>
        <option value="mh_desc">按 V3-MH 误差降序</option>
      </select>
    </label>
    <input id="fSearch" type="text" placeholder="搜索帧号..." />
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
      </div></div>`).join("");
}}
function openModal(idx) {{ curIdx = idx; const d = filtered[idx]; document.getElementById("mImg").src = d.img; document.getElementById("mCaption").textContent = `${{idx+1}}/${{filtered.length}} | ${{d.stem}} | V3-MH ${{d.mh.ang_mean}}°/${{d.mh.z_mae}}mm vs RANSAC ${{d.ransac.ang_mean}}°/${{d.ransac.z_mae}}mm`; document.getElementById("modal").classList.add("open"); }}
function closeModal() {{ document.getElementById("modal").classList.remove("open"); }}
function stepModal(delta) {{ if (curIdx < 0 || !filtered.length) return; openModal((curIdx + delta + filtered.length) % filtered.length); }}
document.addEventListener("keydown", e => {{ if (!document.getElementById("modal").classList.contains("open")) return; if (e.key==="Escape") closeModal(); if (e.key==="ArrowLeft") stepModal(-1); if (e.key==="ArrowRight") stepModal(1); }});
fSuite.addEventListener("change", render); fSort.addEventListener("change", render); fSearch.addEventListener("input", render);
render();
</script></body></html>"""
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Export v3-MH to ONNX and render test-set visualizations.")
    ap.add_argument("--tag", type=str, default="", help="ckpt tag, e.g. p0 / p1 -> M1_v3_mh_irls_ctx_<tag>_best.pt")
    ap.add_argument("--use-cross-attn", action="store_true")
    ap.add_argument("--use-point-sa", action="store_true")
    ap.add_argument("--ctx-layers", type=int, default=1)
    ap.add_argument("--use-learned-query", action="store_true", help="P2: K learned plan queries replace 33 manual hypotheses")
    ap.add_argument("--k-queries", type=int, default=16, help="P2: number of learned plan queries")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints_v3_mh_irls")
    out_dir = os.path.join(PROJECT_ROOT, "results_v3_mh_irls", "vis")
    os.makedirs(out_dir, exist_ok=True)

    ckpt_path = os.path.join(ckpt_dir, f"M1_v3_mh_irls_ctx{'_' + args.tag if args.tag else ''}_best.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"找不到权重: {ckpt_path}\n请先运行: python scripts/train_v3_mh_irls.py --epochs 35")

    # Tagged exports live in their own directory (e.g. checkpoints_v3_mh_irls/p2_onnx/)
    # so P0/P1/P0P1/P2 ONNX artifacts never overwrite each other; untagged stays in ckpt_dir.
    onnx_dir = os.path.join(ckpt_dir, f"{args.tag}_onnx") if args.tag else ckpt_dir
    file_prefix = f"m1_v3_mh_irls_{args.tag}" if args.tag else "m1_v3_mh_irls_ctx"

    m_mh = FrustumDenseFusionPlaneNetV3MH(
        img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True,
        use_cross_attn=args.use_cross_attn, use_point_sa=args.use_point_sa, ctx_layers=args.ctx_layers,
        use_learned_query=args.use_learned_query, k_queries=args.k_queries,
    )
    m_mh.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    onnx_info = export_single_file_onnx(m_mh, onnx_dir, file_prefix=file_prefix)
    with open(os.path.join(PROJECT_ROOT, "results_v3_mh_irls", f"onnx_v3_mh_parity{'_' + args.tag if args.tag else ''}.json"), "w", encoding="utf-8") as f:
        json.dump(onnx_info, f, indent=2)

    m_mh = m_mh.to(device).eval()
    candidates = [
        ("vendor500_test", os.path.join(PROJECT_ROOT, "data/vendor_batch1_500_recentered"), "test"),
        ("daylight_clean", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_daylight"),
        ("dark99_ood", os.path.join(PROJECT_ROOT, "data/real_v13_curated"), "test_dark99"),
    ]
    records: List[Dict[str, Any]] = []
    for key, ddir, sp in candidates:
        if os.path.isfile(os.path.join(ddir, "splits.json")):
            records.extend(render_suite(key, ddir, sp, m_mh, out_dir, device))

    with open(os.path.join(out_dir, "per_frame_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    write_html(onnx_info, records, out_dir)
    print(f"\nALL DONE: {len(records)} frames rendered in {time.time() - t0:.1f}s -> {os.path.join(out_dir, 'index.html')}")


if __name__ == "__main__":
    main()
