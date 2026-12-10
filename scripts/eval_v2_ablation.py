#!/usr/bin/env python3
"""6-way ablation evaluation, dual-stage ONNX export/benchmark, and weighted-WLS visualization."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts.eval_real_ft import (
    CURATED_DIR,
    REAL_99_DIR,
    SYNTH_DIR,
    bench_ort,
    bench_torch,
    build_c4_to_base,
    get_onnx_ops,
    run_zcm_vertical,
    summarize_records,
)
from src.dataset import BaleFrameDataset, collate_frame_batch
from src.geometry import compute_edt_anchor
from src.models.plan2_models import FrustumDenseFusionPlaneNet
from src.models.plan2_v2_models import FrustumDenseFusionPlaneNetV2, InstancePlaneHeadV2OnnxWrapper
from src.models.ransac_baselines import ransac_3d_plane
from src.real_dataset import CuratedBaleDataset, collate_curated_batch

OUT_DIR = os.path.join(PROJECT_ROOT, "results_v2")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
CKPT_V2_DIR = os.path.join(PROJECT_ROOT, "checkpoints_v2")

TENSOR_KEYS = [
    "images", "img_idx", "anchor_2d", "r_c", "R_frustum", "z_init",
    "pt_feat", "pt_uv_grid", "pt_valid", "pt_cam_sample", "aux_lbl",
    "roi_grid", "roi_mask", "n_cam_gt", "z_c_gt", "pc_cam_gt", "valid_gt",
]


@torch.no_grad()
def evaluate_dataset_6way(
    ds: CuratedBaleDataset,
    models: Dict[str, torch.nn.Module],
    device: torch.device,
    T_cam_to_base: Optional[np.ndarray],
    T_base_to_cam: Optional[np.ndarray],
    eval_zcm: bool = True,
    eval_ransac: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]]:
    records_by_method: Dict[str, List[Dict[str, Any]]] = {k: [] for k in models.keys()}
    preds_map: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {k: {} for k in models.keys()}
    if eval_ransac:
        records_by_method["RANSAC-3D"] = []
        preds_map["RANSAC-3D"] = {}
    if eval_zcm:
        records_by_method["ZCM-Vertical"] = []
        preds_map["ZCM-Vertical"] = {}

    alpha_by_model_cond: Dict[str, Dict[str, List[float]]] = {
        k: {} for k, m in models.items() if isinstance(m, FrustumDenseFusionPlaneNetV2)
    }

    for f_idx in range(len(ds)):
        item = ds[f_idx]
        if len(item["instances"]) == 0:
            continue
        stem = item["stem"]
        batch_cpu = collate_curated_batch([item])
        batch_dev = {
            k: (v.to(device) if k in TENSOR_KEYS and torch.is_tensor(v) else v)
            for k, v in batch_cpu.items()
        }

        inst_mask_640 = None
        if eval_zcm:
            msk_path = os.path.join(ds.data_dir, "masks", f"{stem}_inst.png")
            inst_mask_orig = cv2.imread(msk_path, cv2.IMREAD_UNCHANGED)
            inst_mask_640 = cv2.resize(inst_mask_orig, (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)

        neural_outs: Dict[str, Dict[str, np.ndarray]] = {}
        for mname, mdl in models.items():
            out = mdl(batch_dev, return_aux=False)
            d: Dict[str, np.ndarray] = {
                "n_cam": out["n_cam"].cpu().numpy(),
                "z_c": out["z_c"].cpu().numpy(),
                "p_c": out["p_c"].cpu().numpy(),
                "vp": torch.sigmoid(out["valid_logit"]).cpu().numpy(),
            }
            if "alpha" in out:
                d["alpha"] = out["alpha"].cpu().numpy()
                d["geo_ok"] = out["geo_ok"].cpu().numpy()
                d["pt_w_raw"] = out["pt_w_raw"].cpu().numpy()
            neural_outs[mname] = d

        n_inst = len(batch_cpu["obj_ids"])
        for b in range(n_inst):
            oid = int(batch_cpu["obj_ids"][b])
            cond = batch_cpu["conditions"][b]
            tier = batch_cpu["label_tiers"][b]
            sup_reg = bool(float(batch_cpu["supervise_reg"][b]) > 0.5)
            sup_val = bool(float(batch_cpu["supervise_valid"][b]) > 0.5)
            valid_gt = float(batch_cpu["valid_gt"][b])
            n_gt = batch_cpu["n_cam_gt"][b].numpy().astype(np.float64)
            z_gt = float(batch_cpu["z_c_gt"][b])
            rc = batch_cpu["r_c"][b].numpy().astype(np.float64)
            pts_raw = batch_cpu["raw_pts_cam_list"][b].astype(np.float64)

            aux_l = batch_cpu["aux_lbl"][b].numpy()
            pt_val = batch_cpu["pt_valid"][b].numpy() > 0.5
            pts_samp = batch_cpu["pt_cam_sample"][b].numpy().astype(np.float64)
            body_pts = pts_samp[(aux_l == 2) & pt_val]

            def record_pred(
                method_name: str,
                n_p: np.ndarray,
                z_p: float,
                p_p: np.ndarray,
                vp: float,
                extra: Optional[Dict[str, Any]] = None,
            ) -> None:
                n_p = n_p / (np.linalg.norm(n_p) + 1e-12)
                if n_p[2] > 0:
                    n_p = -n_p
                ang = float(np.degrees(np.arccos(np.clip(np.dot(n_p, n_gt), -1.0, 1.0))))
                d_mm = abs(float(z_p) - z_gt) * 1000.0
                if len(body_pts) > 0:
                    b_res = np.abs((body_pts - p_p[None, :]) @ n_p)
                    b_p50 = float(np.median(b_res) * 1000.0)
                    b_p95 = float(np.percentile(b_res, 95) * 1000.0)
                    b_in3 = float(np.mean(b_res < 0.03))
                else:
                    b_p50, b_p95, b_in3 = None, None, None
                rec = {
                    "stem": stem,
                    "obj_id": oid,
                    "condition": cond,
                    "label_tier": tier,
                    "supervise_reg": sup_reg,
                    "supervise_valid": sup_val,
                    "valid_gt": valid_gt,
                    "ang_deg": ang,
                    "depth_mm": d_mm,
                    "body_res_p50_mm": b_p50,
                    "body_res_p95_mm": b_p95,
                    "body_in3cm": b_in3,
                    "valid_prob": float(vp),
                }
                records_by_method[method_name].append(rec)
                pm = {
                    "n_cam": n_p.astype(np.float64),
                    "z_c": float(z_p),
                    "p_c": p_p.astype(np.float64),
                    "valid_prob": float(vp),
                    "ang_deg": ang,
                    "depth_mm": d_mm,
                }
                if extra:
                    pm.update(extra)
                preds_map[method_name][(stem, oid)] = pm

            for mname, no in neural_outs.items():
                extra = None
                if "alpha" in no:
                    alp = float(no["alpha"][b])
                    gok = float(no["geo_ok"][b])
                    cond_key = cond if sup_reg else f"{cond}_{tier}"
                    alpha_by_model_cond[mname].setdefault(cond_key, []).append(alp)
                    extra = {
                        "alpha": alp,
                        "geo_ok": gok,
                        "pt_w_raw": no["pt_w_raw"][b].copy(),
                    }
                record_pred(
                    mname,
                    no["n_cam"][b].astype(np.float64),
                    float(no["z_c"][b]),
                    no["p_c"][b].astype(np.float64),
                    float(no["vp"][b]),
                    extra=extra,
                )

            if eval_ransac:
                n_r, z_r, p_r, vp_r = ransac_3d_plane(pts_raw, rc, seed=100 + f_idx * 50 + oid)
                record_pred("RANSAC-3D", n_r, z_r, p_r, vp_r)

            if eval_zcm and inst_mask_640 is not None and T_cam_to_base is not None:
                _, _, edt_map = compute_edt_anchor(inst_mask_640 == (oid + 1))
                n_z, z_z, p_z, vp_z = run_zcm_vertical(
                    pts_raw, ds.K, ds.W, ds.H, edt_map, rc, T_cam_to_base, T_base_to_cam,
                    seed=100 + f_idx * 50 + oid,
                )
                record_pred("ZCM-Vertical", n_z, z_z, p_z, vp_z)

    summaries = {m: summarize_records(recs, include_valid_metrics=True) for m, recs in records_by_method.items()}
    for mname, cond_dict in alpha_by_model_cond.items():
        summaries[mname]["mean_alpha_by_condition"] = {
            ck: {"n": len(vals), "mean_alpha": round(float(np.mean(vals)), 4)}
            for ck, vals in sorted(cond_dict.items())
        }
    return summaries, preds_map


@torch.no_grad()
def evaluate_full_99_audit_6way(
    models: Dict[str, torch.nn.Module],
    device: torch.device,
    T_cam_to_base: np.ndarray,
    T_base_to_cam: np.ndarray,
) -> Dict[str, Any]:
    ds99 = BaleFrameDataset(REAL_99_DIR, augment=False)
    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"vp": [], "res_mm": [], "in3": []} for m in list(models.keys()) + ["RANSAC-3D", "ZCM-Vertical"]
    }
    n_total_inst = 0

    for f_idx in range(len(ds99)):
        item = ds99[f_idx]
        if len(item["instances"]) == 0:
            continue
        stem = item["stem"]
        batch_cpu = collate_frame_batch([item])
        batch_dev = {k: (v.to(device) if k in TENSOR_KEYS and torch.is_tensor(v) else v) for k, v in batch_cpu.items()}

        msk_path = os.path.join(REAL_99_DIR, "masks", f"{stem}_inst.png")
        inst_mask_640 = cv2.resize(cv2.imread(msk_path, cv2.IMREAD_UNCHANGED), (ds99.W, ds99.H), interpolation=cv2.INTER_NEAREST)

        neural_outs = {}
        for mname, mdl in models.items():
            out = mdl(batch_dev, return_aux=False)
            neural_outs[mname] = (
                out["n_cam"].cpu().numpy(),
                out["p_c"].cpu().numpy(),
                torch.sigmoid(out["valid_logit"]).cpu().numpy(),
            )

        for b in range(len(batch_cpu["obj_ids"])):
            n_total_inst += 1
            oid = int(batch_cpu["obj_ids"][b])
            pts = batch_cpu["raw_pts_cam_list"][b].astype(np.float64)
            rc = batch_cpu["r_c"][b].numpy().astype(np.float64)

            def add_stat(mname: str, n_p: np.ndarray, p_p: np.ndarray, vp: float) -> None:
                stats[mname]["vp"].append(float(vp))
                if len(pts) > 0:
                    res = np.abs((pts - p_p[None, :]) @ (n_p / (np.linalg.norm(n_p) + 1e-12)))
                    stats[mname]["res_mm"].append(float(np.median(res) * 1000.0))
                    stats[mname]["in3"].append(float(np.mean(res < 0.03)))

            for mname in models:
                n_arr, p_arr, vp_arr = neural_outs[mname]
                add_stat(mname, n_arr[b].astype(np.float64), p_arr[b].astype(np.float64), float(vp_arr[b]))

            n_r, _, p_r, vp_r = ransac_3d_plane(pts, rc, seed=200 + f_idx * 50 + oid)
            add_stat("RANSAC-3D", n_r, p_r, vp_r)

            _, _, edt_map = compute_edt_anchor(inst_mask_640 == (oid + 1))
            n_z, _, p_z, vp_z = run_zcm_vertical(
                pts, ds99.K, ds99.W, ds99.H, edt_map, rc, T_cam_to_base, T_base_to_cam,
                seed=200 + f_idx * 50 + oid,
            )
            add_stat("ZCM-Vertical", n_z, p_z, vp_z)

    summary = {"n_frames": len(ds99), "n_instances": n_total_inst, "methods": {}}
    for mname, d in stats.items():
        vp = np.array(d["vp"], dtype=np.float64)
        res = np.array(d["res_mm"], dtype=np.float64)
        in3 = np.array(d["in3"], dtype=np.float64)
        summary["methods"][mname] = {
            "pass_rate_at_0.5": round(float(np.mean(vp >= 0.5)), 4),
            "mean_valid_prob": round(float(np.mean(vp)), 4),
            "raw_pts_med_res_mm": round(float(np.median(res)), 2) if len(res) else None,
            "raw_pts_in3cm_pct": round(float(np.mean(in3) * 100.0), 2) if len(in3) else None,
        }
    return summary


def export_and_benchmark_v2(
    model_v2: FrustumDenseFusionPlaneNetV2,
    ckpt_path: str,
    tag: str,
    use_inter_ctx: bool,
    sample_ds: CuratedBaleDataset,
    device: torch.device,
) -> Dict[str, Any]:
    os.makedirs(CKPT_V2_DIR, exist_ok=True)
    enc_onnx = os.path.join(CKPT_V2_DIR, f"{tag}_image_encoder.onnx")
    head_onnx = os.path.join(CKPT_V2_DIR, f"{tag}_instance_head.onnx")

    model_v2.eval()
    img_enc = model_v2.img_backbone.eval()
    inst_wrap = InstancePlaneHeadV2OnnxWrapper(model_v2.inst_head).eval()

    total_params = sum(p.numel() for p in model_v2.parameters())
    aux_params = sum(p.numel() for p in model_v2.inst_head.aux_head.parameters()) if model_v2.inst_head.aux_head is not None else 0
    infer_params = total_params - aux_params

    loader = DataLoader(sample_ds, batch_size=2, shuffle=False, collate_fn=collate_curated_batch)
    real_batch = next(iter(loader))
    real_img = real_batch["images"][:1].to(device)

    torch.onnx.export(
        img_enc, (real_img,), enc_onnx,
        opset_version=17, dynamo=False,
        input_names=["image"], output_names=["feat_map"],
    )
    enc_ops = get_onnx_ops(enc_onnx)

    B_dummy = 4
    with torch.no_grad():
        dummy_feat = img_enc(real_img)
    in_names = ["feat_map", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"]
    out_names = ["n_cam", "z_c", "p_c", "valid_logit"]
    dyn_axes = {k: {0: "batch_inst"} for k in in_names[1:] + out_names}
    dummy_inputs = (
        dummy_feat,
        real_batch["pt_feat"][:B_dummy].to(device),
        real_batch["pt_uv_grid"][:B_dummy].to(device),
        real_batch["pt_valid"][:B_dummy].to(device),
        real_batch["roi_grid"][:B_dummy].to(device),
        real_batch["roi_mask"][:B_dummy].to(device),
        real_batch["R_frustum"][:B_dummy].to(device),
        real_batch["r_c"][:B_dummy].to(device),
        real_batch["z_init"][:B_dummy].to(device),
    )
    torch.onnx.export(
        inst_wrap, dummy_inputs, head_onnx,
        opset_version=17, dynamo=False,
        input_names=in_names, output_names=out_names, dynamic_axes=dyn_axes,
    )
    head_ops = get_onnx_ops(head_onnx)
    forbidden = [op for op in (set(enc_ops) | set(head_ops)) if any(x in op.upper() for x in ["SVD", "EIGH", "INVERSE", "SOLVE"])]
    assert not forbidden, f"Forbidden ops exported in {tag}: {forbidden}"

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    enc_sess = ort.InferenceSession(enc_onnx, providers=providers)
    head_sess = ort.InferenceSession(head_onnx, providers=providers)

    n_avail = len(real_batch["z_init"])
    rep = (16 + n_avail - 1) // n_avail

    def get_slice(key: str, B: int) -> torch.Tensor:
        t = real_batch[key]
        tiled = t.repeat((rep,) + (1,) * (t.ndim - 1))
        return tiled[:B].to(device)

    tmp_npz = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    tmp_npz_path = tmp_npz.name
    tmp_npz.close()
    try:
        np.savez(
            tmp_npz_path,
            image=real_img.cpu().numpy(),
            pt_feat=get_slice("pt_feat", 16).cpu().numpy(),
            pt_uv_grid=get_slice("pt_uv_grid", 16).cpu().numpy(),
            pt_valid=get_slice("pt_valid", 16).cpu().numpy(),
            roi_grid=get_slice("roi_grid", 16).cpu().numpy(),
            roi_mask=get_slice("roi_mask", 16).cpu().numpy(),
            R_frustum=get_slice("R_frustum", 16).cpu().numpy(),
            r_c=get_slice("r_c", 16).cpu().numpy(),
            z_init=get_slice("z_init", 16).cpu().numpy(),
        )
        parity_script = f"""
import os, sys, json, numpy as np
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch, onnxruntime as ort
sys.path.insert(0, {PROJECT_ROOT!r})
from src.models.plan2_v2_models import FrustumDenseFusionPlaneNetV2, InstancePlaneHeadV2OnnxWrapper
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
mdl = FrustumDenseFusionPlaneNetV2(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx={use_inter_ctx!r}).to(dev)
mdl.load_state_dict(torch.load({ckpt_path!r}, map_location="cpu", weights_only=False)["state_dict"], strict=True)
mdl.eval()
enc = mdl.img_backbone.eval()
head = InstancePlaneHeadV2OnnxWrapper(mdl.inst_head).eval()
es = ort.InferenceSession({enc_onnx!r}, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
hs = ort.InferenceSession({head_onnx!r}, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
z = np.load({tmp_npz_path!r})
img_t = torch.from_numpy(z["image"]).to(dev)
with torch.no_grad():
    fm_t = enc(img_t)
    fm_np = fm_t.cpu().numpy()
ort_fm = es.run(None, {{"image": z["image"]}})[0]
enc_diff = float(np.max(np.abs(fm_np - ort_fm)))
assert enc_diff <= 2e-4, f"Encoder ONNX parity exceeded 2e-4: {{enc_diff}}"
by_b = {{}}
out_names = ["n_cam", "z_c", "p_c", "valid_logit"]
for B in [1, 4, 8, 16]:
    pt_f = torch.from_numpy(z["pt_feat"][:B]).to(dev)
    uv_g = torch.from_numpy(z["pt_uv_grid"][:B]).to(dev)
    pt_v = torch.from_numpy(z["pt_valid"][:B]).to(dev)
    rg = torch.from_numpy(z["roi_grid"][:B]).to(dev)
    rm = torch.from_numpy(z["roi_mask"][:B]).to(dev)
    R_fr = torch.from_numpy(z["R_frustum"][:B]).to(dev)
    rc = torch.from_numpy(z["r_c"][:B]).to(dev)
    zi = torch.from_numpy(z["z_init"][:B]).to(dev)
    with torch.no_grad():
        po = head(fm_t, pt_f, uv_g, pt_v, rg, rm, R_fr, rc, zi)
    feed = {{
        "feat_map": fm_np, "pt_feat": z["pt_feat"][:B], "pt_uv_grid": z["pt_uv_grid"][:B],
        "pt_valid": z["pt_valid"][:B], "roi_grid": z["roi_grid"][:B],
        "roi_mask": z["roi_mask"][:B], "R_frustum": z["R_frustum"][:B],
        "r_c": z["r_c"][:B], "z_init": z["z_init"][:B],
    }}
    oo = hs.run(None, feed)
    diffs = {{n: float(np.max(np.abs(p.cpu().numpy() - o))) for n, p, o in zip(out_names, po, oo)}}
    vp_pt = 1.0 / (1.0 + np.exp(-po[3].cpu().numpy()))
    vp_ort = 1.0 / (1.0 + np.exp(-oo[3]))
    diffs["valid_prob"] = float(np.max(np.abs(vp_pt - vp_ort)))
    for kd, vd in diffs.items():
        assert vd <= 2e-4, f"Head ONNX parity B={{B}} {{kd}}={{vd}} > 2e-4"
    by_b[str(B)] = {{k: round(v, 7) for k, v in diffs.items()}}
zpt_v = np.zeros_like(z["pt_valid"][:1])
zpt_f = np.zeros_like(z["pt_feat"][:1])
with torch.no_grad():
    z_po = head(fm_t, torch.from_numpy(zpt_f).to(dev), torch.from_numpy(z["pt_uv_grid"][:1]).to(dev),
                torch.from_numpy(zpt_v).to(dev), torch.from_numpy(z["roi_grid"][:1]).to(dev),
                torch.from_numpy(z["roi_mask"][:1]).to(dev), torch.from_numpy(z["R_frustum"][:1]).to(dev),
                torch.from_numpy(z["r_c"][:1]).to(dev), torch.from_numpy(z["z_init"][:1]).to(dev))
z_oo = hs.run(None, {{
    "feat_map": fm_np, "pt_feat": zpt_f, "pt_uv_grid": z["pt_uv_grid"][:1], "pt_valid": zpt_v,
    "roi_grid": z["roi_grid"][:1], "roi_mask": z["roi_mask"][:1],
    "R_frustum": z["R_frustum"][:1], "r_c": z["r_c"][:1], "z_init": z["z_init"][:1],
}})
for pn, p, o in zip(out_names, z_po, z_oo):
    assert np.all(np.isfinite(o)), f"Zero-point ONNX non-finite: {{pn}}"
    assert float(np.max(np.abs(p.cpu().numpy() - o))) <= 2e-4, f"Zero-point parity failed: {{pn}}"
assert float(np.max(np.abs(z_oo[3]))) < 50.0, f"Zero-point valid_logit exploded: {{z_oo[3]}}"
print("PARITY_JSON:" + json.dumps({{"enc_max_diff": enc_diff, "by_b": by_b}}))
"""
        env_p = dict(os.environ)
        env_p["NVIDIA_TF32_OVERRIDE"] = "0"
        proc = subprocess.run([sys.executable, "-c", parity_script], env=env_p, capture_output=True, text=True, check=True)
        pline = [ln for ln in proc.stdout.splitlines() if ln.startswith("PARITY_JSON:")][-1]
        pres = json.loads(pline.split("PARITY_JSON:", 1)[1])
        enc_max_diff = float(pres["enc_max_diff"])
        parity_by_b = pres["by_b"]
    finally:
        if os.path.exists(tmp_npz_path):
            os.remove(tmp_npz_path)

    with torch.no_grad():
        pt_feat_map_t = img_enc(real_img)
        pt_feat_map = pt_feat_map_t.cpu().numpy()

    enc_fp32_ms = bench_torch(lambda: img_enc(real_img))
    enc_ort_ms = bench_ort(enc_sess, {"image": real_img.cpu().numpy()})

    by_batch: Dict[str, Any] = {}
    for B in [1, 4, 8, 16]:
        pt_f = get_slice("pt_feat", B)
        uv_g = get_slice("pt_uv_grid", B)
        pt_v = get_slice("pt_valid", B)
        rg = get_slice("roi_grid", B)
        rm = get_slice("roi_mask", B)
        R_fr = get_slice("R_frustum", B)
        rc = get_slice("r_c", B)
        zi = get_slice("z_init", B)
        feed = {
            "feat_map": pt_feat_map, "pt_feat": pt_f.cpu().numpy(), "pt_uv_grid": uv_g.cpu().numpy(),
            "pt_valid": pt_v.cpu().numpy(), "roi_grid": rg.cpu().numpy(), "roi_mask": rm.cpu().numpy(),
            "R_frustum": R_fr.cpu().numpy(), "r_c": rc.cpu().numpy(), "z_init": zi.cpu().numpy(),
        }
        head_torch_ms = bench_torch(lambda: inst_wrap(pt_feat_map_t, pt_f, uv_g, pt_v, rg, rm, R_fr, rc, zi))
        head_ort_ms = bench_ort(head_sess, feed)
        by_batch[str(B)] = {
            "parity_max_diff": parity_by_b[str(B)],
            "head_torch_fp32_ms": round(head_torch_ms, 3),
            "head_ort_ms": round(head_ort_ms, 3),
            "total_torch_fp32_ms": round(enc_fp32_ms + head_torch_ms, 3),
            "total_ort_ms": round(enc_ort_ms + head_ort_ms, 3),
        }

    return {
        "total_params": total_params,
        "infer_params": infer_params,
        "pruned_aux_params": aux_params,
        "encoder_onnx": enc_onnx,
        "head_onnx": head_onnx,
        "encoder_onnx_ops": enc_ops,
        "head_onnx_ops": head_ops,
        "encoder_parity_max_diff": enc_max_diff,
        "encoder_torch_fp32_ms": round(enc_fp32_ms, 3),
        "encoder_ort_ms": round(enc_ort_ms, 3),
        "ort_providers": enc_sess.get_providers(),
        "by_batch_size": by_batch,
    }


def render_ablation_sheet(
    ds: CuratedBaleDataset,
    preds_map: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]],
    out_png: str,
    title: str,
    max_rows: int = 6,
) -> None:
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    v1_p = preds_map["M1_real_ft"]
    wls_p = preds_map["M1_v2_wls"]
    ctx_p = preds_map["M1_v2_wls_ctx"]

    cands = []
    for i in range(len(ds)):
        item = ds[i]
        stem = item["stem"]
        for inst in item["instances"]:
            oid = int(inst["obj_id"])
            key = (stem, oid)
            if key not in ctx_p or key not in v1_p or key not in wls_p:
                continue
            tier = inst["label_tier"]
            if tier == "uncertain_unlabeled":
                continue
            gain = (
                v1_p[key]["ang_deg"] - ctx_p[key]["ang_deg"]
                if inst["supervise_reg"] > 0.5
                else (v1_p[key]["valid_prob"] - ctx_p[key]["valid_prob"]) * 25.0
            )
            cands.append({
                "stem": stem,
                "obj_id": oid,
                "cond": inst["condition"],
                "tier": tier,
                "sup_reg": bool(inst["supervise_reg"] > 0.5),
                "inst": inst,
                "v1": v1_p[key],
                "wls": wls_p[key],
                "ctx": ctx_p[key],
                "gain": gain,
            })

    selected: List[Dict[str, Any]] = []
    seen_stems = set()
    buckets = [
        lambda c: c["cond"] == "bulge_real" and c["sup_reg"],
        lambda c: c["cond"] == "tilted_real" and c["sup_reg"],
        lambda c: c["cond"] == "clean_real" and c["sup_reg"] and c["v1"]["ang_deg"] > 6.0,
        lambda c: c["cond"] == "clean_real" and c["sup_reg"],
        lambda c: c["tier"] == "invalid_confirmed",
        lambda c: c["sup_reg"],
    ]
    for bfn in buckets:
        matches = sorted([c for c in cands if bfn(c)], key=lambda x: x["gain"], reverse=True)
        for m in matches:
            if (m["stem"], m["obj_id"]) in {(s["stem"], s["obj_id"]) for s in selected}:
                continue
            if m["stem"] in seen_stems and len(matches) > 1:
                continue
            selected.append(m)
            seen_stems.add(m["stem"])
            break
    for c in sorted(cands, key=lambda x: x["gain"], reverse=True):
        if len(selected) >= max_rows:
            break
        if (c["stem"], c["obj_id"]) not in {(s["stem"], s["obj_id"]) for s in selected}:
            selected.append(c)

    if not selected:
        return

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 3, figsize=(17.0, 3.65 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)

    for r_i, s in enumerate(selected):
        stem = s["stem"]
        oid = s["obj_id"]
        inst = s["inst"]
        v1, wls, ctx = s["v1"], s["wls"], s["ctx"]

        img_path = os.path.join(ds.data_dir, "images", f"{stem}{ds.img_ext}")
        msk_path = os.path.join(ds.data_dir, "masks", f"{stem}_inst.png")
        img_rgb = cv2.cvtColor(cv2.resize(cv2.imread(img_path, cv2.IMREAD_COLOR), (ds.W, ds.H)), cv2.COLOR_BGR2RGB)
        if float(img_rgb.mean()) < 40.0:
            img_disp = np.clip((img_rgb.astype(np.float32) / 255.0) ** (1.0 / 2.2) * 2.5, 0.0, 1.0)
            dark_note = " (gamma-lifted)"
        else:
            img_disp = img_rgb.astype(np.float32) / 255.0
            dark_note = ""

        inst_mask = cv2.resize(cv2.imread(msk_path, cv2.IMREAD_UNCHANGED), (ds.W, ds.H), interpolation=cv2.INTER_NEAREST)
        mask_bool = inst_mask == (oid + 1)

        ax0 = axes[r_i, 0]
        overlay = img_disp.copy()
        overlay[mask_bool] = overlay[mask_bool] * 0.55 + np.array([0.1, 0.55, 0.9], dtype=np.float32) * 0.45
        ax0.imshow(overlay)
        ys, xs = np.nonzero(mask_bool)
        if len(xs) > 0:
            ax0.set_xlim(max(0, int(xs.min()) - 45), min(ds.W - 1, int(xs.max()) + 45))
            ax0.set_ylim(min(ds.H - 1, int(ys.max()) + 35), max(0, int(ys.min()) - 35))
        ax0.plot(float(inst["anchor_2d"][0]), float(inst["anchor_2d"][1]), "w*", markersize=8)

        def proj_arrow(pc_vec: np.ndarray, n_vec: np.ndarray, col: str, lbl: str, ls: str = "-") -> None:
            p_tip = pc_vec + 0.35 * n_vec
            if pc_vec[2] > 0.1 and p_tip[2] > 0.1:
                u0 = ds.K[0, 0] * pc_vec[0] / pc_vec[2] + ds.K[0, 2]
                v0 = ds.K[1, 1] * pc_vec[1] / pc_vec[2] + ds.K[1, 2]
                u1 = ds.K[0, 0] * p_tip[0] / p_tip[2] + ds.K[0, 2]
                v1 = ds.K[1, 1] * p_tip[1] / p_tip[2] + ds.K[1, 2]
                ax0.plot([u0, u1], [v0, v1], color=col, linestyle=ls, linewidth=2.1, label=lbl)

        if s["sup_reg"]:
            proj_arrow(inst["pc_cam_gt"], inst["n_cam_gt"], "#00FF00", "GT")
        proj_arrow(v1["p_c"], v1["n_cam"], "#FF8C00", f"M1_ft(v={v1['valid_prob']:.2f})", ls="--")
        proj_arrow(wls["p_c"], wls["n_cam"], "#E040FB", f"V2_wls(v={wls['valid_prob']:.2f})", ls=":")
        proj_arrow(ctx["p_c"], ctx["n_cam"], "#00FFFF", f"V2_ctx(v={ctx['valid_prob']:.2f})", ls="-")
        ax0.set_title(f"{stem}#{oid} [{s['cond']}/{s['tier']}]{dark_note} alpha={ctx.get('alpha', 0.0):.2f}", fontsize=8.8)
        ax0.legend(loc="upper right", fontsize=6.8, framealpha=0.78)
        ax0.axis("off")

        R_fr = inst["R_frustum"]
        z_ref = float(inst["pc_cam_gt"][2]) if s["sup_reg"] else float(inst["z_init"])
        pc_ref = z_ref * inst["r_c"]
        pv_mask = inst["pt_valid"] > 0.5
        pts_samp = inst["pt_cam_sample"][pv_mask]
        w_samp = ctx["pt_w_raw"][pv_mask] if "pt_w_raw" in ctx else np.ones(len(pts_samp))
        pts_f = (pts_samp - pc_ref[None, :]) @ R_fr.T if len(pts_samp) > 0 else np.zeros((0, 3))
        if len(pts_f) > 0:
            cm = (np.abs(pts_f[:, 0]) < 1.5) & (np.abs(pts_f[:, 1]) < 1.5) & (np.abs(pts_f[:, 2]) < 1.0)
            pts_f = pts_f[cm]
            w_f = w_samp[cm]
        else:
            w_f = np.zeros((0,))

        def to_fr_plane(n_v: np.ndarray, p_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            nf = R_fr @ n_v
            nf /= (np.linalg.norm(nf) + 1e-12)
            pf = R_fr @ (p_v - pc_ref)
            return nf, pf

        for col_idx, (ax_idx, ax_name) in [(1, (0, "X_fr (m)")), (2, (1, "Y_fr (m)"))]:
            ax = axes[r_i, col_idx]
            if len(pts_f) > 0:
                sc = ax.scatter(pts_f[:, ax_idx], pts_f[:, 2], c=w_f, cmap="RdYlGn", vmin=0.0, vmax=1.0, s=12, alpha=0.82)
                if col_idx == 2:
                    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label="w_i")
            ts = np.linspace(-0.55, 0.55, 25)

            def draw_slice(n_v: np.ndarray, p_v: np.ndarray, col: str, lbl: str, ls: str = "-") -> None:
                nf, pf = to_fr_plane(n_v, p_v)
                nz = nf[2]
                if abs(nz) < 1e-3:
                    return
                zs = pf[2] - (nf[ax_idx] * (ts - pf[ax_idx])) / nz
                ax.plot(ts, zs, color=col, linestyle=ls, linewidth=1.9, label=lbl)

            if s["sup_reg"]:
                draw_slice(inst["n_cam_gt"], inst["pc_cam_gt"], "#00BB00", "GT")
                l_v1 = f"M1_ft ({v1['ang_deg']:.1f}°, {v1['depth_mm']:.0f}mm)"
                l_w = f"V2_wls ({wls['ang_deg']:.1f}°, {wls['depth_mm']:.0f}mm)"
                l_c = f"V2_ctx ({ctx['ang_deg']:.1f}°, {ctx['depth_mm']:.0f}mm)"
            else:
                l_v1 = f"M1_ft (vp={v1['valid_prob']:.2f})"
                l_w = f"V2_wls (vp={wls['valid_prob']:.2f})"
                l_c = f"V2_ctx (vp={ctx['valid_prob']:.2f})"

            draw_slice(v1["n_cam"], v1["p_c"], "#FF8C00", l_v1, ls="--")
            draw_slice(wls["n_cam"], wls["p_c"], "#C51162", l_w, ls=":")
            draw_slice(ctx["n_cam"], ctx["p_c"], "#00AAAA", l_c, ls="-")
            ax.axhline(0.0, color="#CCCCCC", linewidth=0.8)
            ax.set_xlim(-0.7, 0.7)
            ax.set_ylim(-0.35, 0.35)
            ax.set_xlabel(ax_name, fontsize=8)
            ax.set_ylabel("Z_fr (m)", fontsize=8)
            ax.grid(True, alpha=0.25)
            if col_idx == 1:
                ax.legend(loc="upper right", fontsize=6.6, framealpha=0.84)

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(CURATED_DIR, "calib/camera_lidar_calib.json")) as f:
        calib = json.load(f)
    T_c2l = np.array(calib["extrinsic"]["T_cam_to_lidar"], dtype=np.float64)
    T_cam_to_base = build_c4_to_base() @ T_c2l
    T_base_to_cam = np.linalg.inv(T_cam_to_base)

    # Load all 4 neural models
    m_sy = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device).eval()
    m_sy.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "checkpoints/M1_best.pt"), map_location="cpu", weights_only=False)["state_dict"], strict=True)

    m_ft = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device).eval()
    m_ft.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "checkpoints_real_ft/M1_real_ft_best.pt"), map_location="cpu", weights_only=False)["state_dict"], strict=True)

    ckpt_wls_path = os.path.join(CKPT_V2_DIR, "M1_v2_wls_best.pt")
    m_wls = FrustumDenseFusionPlaneNetV2(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=False).to(device).eval()
    ckpt_wls = torch.load(ckpt_wls_path, map_location="cpu", weights_only=False)
    m_wls.load_state_dict(ckpt_wls["state_dict"], strict=True)

    ckpt_ctx_path = os.path.join(CKPT_V2_DIR, "M1_v2_wls_ctx_best.pt")
    m_ctx = FrustumDenseFusionPlaneNetV2(img_ch=32, pt_ch=12, pretrained=False, include_aux=True, use_inter_ctx=True).to(device).eval()
    ckpt_ctx = torch.load(ckpt_ctx_path, map_location="cpu", weights_only=False)
    m_ctx.load_state_dict(ckpt_ctx["state_dict"], strict=True)

    models = {
        "M1_synth_baseline": m_sy,
        "M1_real_ft": m_ft,
        "M1_v2_wls": m_wls,
        "M1_v2_wls_ctx": m_ctx,
    }

    print("Evaluating 6 methods on test_daylight (30f)...", flush=True)
    ds_day = CuratedBaleDataset(CURATED_DIR, split="test_daylight", augment=False, is_real=True)
    sum_day, preds_day = evaluate_dataset_6way(ds_day, models, device, T_cam_to_base, T_base_to_cam, eval_zcm=True, eval_ransac=True)

    print("Evaluating 6 methods on test_dark99 (25f)...", flush=True)
    ds_dark = CuratedBaleDataset(CURATED_DIR, split="test_dark99", augment=False, is_real=True)
    sum_dark, preds_dark = evaluate_dataset_6way(ds_dark, models, device, T_cam_to_base, T_base_to_cam, eval_zcm=True, eval_ransac=True)

    print("Evaluating full 99-frame old99 audit (628 instances)...", flush=True)
    sum_old99 = evaluate_full_99_audit_6way(models, device, T_cam_to_base, T_base_to_cam)

    print("Evaluating bale_v13_synth test split (70f)...", flush=True)
    ds_syn = CuratedBaleDataset(SYNTH_DIR, split="test", augment=False, is_real=False)
    sum_syn, _ = evaluate_dataset_6way(ds_syn, models, device, None, None, eval_zcm=False, eval_ransac=True)

    print("Exporting dual-stage ONNX & benchmarking M1_v2_wls...", flush=True)
    onnx_wls = export_and_benchmark_v2(m_wls, ckpt_wls_path, "m1_v2_wls", False, ds_day, device)

    print("Exporting dual-stage ONNX & benchmarking M1_v2_wls_ctx...", flush=True)
    onnx_ctx = export_and_benchmark_v2(m_ctx, ckpt_ctx_path, "m1_v2_wls_ctx", True, ds_day, device)

    print("Rendering weighted-WLS ablation contact sheets...", flush=True)
    plot_day = os.path.join(PLOTS_DIR, "ablation_daylight.png")
    plot_dark = os.path.join(PLOTS_DIR, "ablation_dark99.png")
    render_ablation_sheet(ds_day, preds_day, plot_day, "Daylight Ablation: M1_real_ft vs M1_v2_wls vs M1_v2_wls_ctx (points colored by w_i)")
    render_ablation_sheet(ds_dark, preds_dark, plot_dark, "Dark-Warehouse Ablation: M1_real_ft vs M1_v2_wls vs M1_v2_wls_ctx (points colored by w_i)")

    report = {
        "checkpoints": {
            "M1_v2_wls": {"epoch": ckpt_wls.get("epoch"), "val_metrics": ckpt_wls.get("val_metrics"), "synth_val": ckpt_wls.get("synth_val_metrics")},
            "M1_v2_wls_ctx": {"epoch": ckpt_ctx.get("epoch"), "val_metrics": ckpt_ctx.get("val_metrics"), "synth_val": ckpt_ctx.get("synth_val_metrics")},
        },
        "test_daylight": sum_day,
        "test_dark99": sum_dark,
        "full_old99_audit": sum_old99,
        "bale_v13_synth_test": sum_syn,
        "onnx_benchmark": {
            "M1_v2_wls": onnx_wls,
            "M1_v2_wls_ctx": onnx_ctx,
        },
        "plots": {"ablation_daylight": plot_day, "ablation_dark99": plot_dark},
    }
    out_json = os.path.join(OUT_DIR, "eval_v2_ablation.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== 6-WAY ABLATION SUMMARY ===")
    for sp_name, sdict in [("test_daylight", sum_day), ("test_dark99", sum_dark), ("bale_v13_synth_test", sum_syn)]:
        print(f"\n[{sp_name}]")
        for mname, md in sdict.items():
            reg = md.get("regression") or {}
            val = md.get("validity") or {}
            print(
                f"  {mname:18s} | N={reg.get('normal_mean_deg')} p50={reg.get('normal_p50_deg')} p95={reg.get('normal_p95_deg')} | "
                f"Z_mae={reg.get('depth_mae_mm')} p95={reg.get('depth_p95_mm')} | body_p50={reg.get('body_res_p50_med_mm')} | "
                f"auc={val.get('valid_auroc')} f1={val.get('valid_f1_at_0.5')} passA={val.get('tier_a_pass_rate')} fpB={val.get('tier_b_fp_rate')}"
            )
    print("\n[ONNX M1_v2_wls]", json.dumps(onnx_wls["by_batch_size"], indent=2))
    print("\n[ONNX M1_v2_wls_ctx]", json.dumps(onnx_ctx["by_batch_size"], indent=2))
    print(f"Saved report -> {out_json}")


if __name__ == "__main__":
    main()
