#!/usr/bin/env python3
"""Export inference-only M1 ONNX models, audit ONNX ops, verify parity, and benchmark RTX 4090 latency."""

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.dataset import BaleFrameDataset, collate_frame_batch
from src.models.plan2_models import FrustumDenseFusionPlaneNet, InstancePlaneHeadOnnxWrapper


def get_onnx_ops(onnx_path: str) -> List[str]:
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    return sorted({n.op_type for n in model.graph.node})


def estimate_macs(model: torch.nn.Module, dummy_args) -> int:
    """Count exact Conv1d / Conv2d / Linear MACs via forward hooks."""
    total_macs = 0
    handles = []

    def hook_fn(mod, inp, out):
        nonlocal total_macs
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d)):
            x = inp[0]
            out_elems = int(out.numel())
            k = 1
            for ks in mod.kernel_size:
                k *= ks
            total_macs += out_elems * (mod.in_channels // mod.groups) * k
        elif isinstance(mod, torch.nn.Linear):
            batch_elems = int(out.numel()) // mod.out_features
            total_macs += batch_elems * mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear)):
            handles.append(m.register_forward_hook(hook_fn))
    with torch.no_grad():
        model(*dummy_args)
    for h in handles:
        h.remove()
    return total_macs


def bench_torch(fn, runs_warmup: int = 100, runs_timed: int = 200) -> float:
    with torch.no_grad():
        for _ in range(runs_warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs_timed):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / runs_timed


def bench_ort(sess: ort.InferenceSession, feed: Dict[str, np.ndarray], runs_warmup: int = 100, runs_timed: int = 200) -> float:
    for _ in range(runs_warmup):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs_timed):
        sess.run(None, feed)
    return (time.perf_counter() - t0) * 1000.0 / runs_timed


def main():
    device = torch.device("cuda")
    ckpt_path = os.path.join(ROOT, "checkpoints/M1_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    img_enc = model.img_backbone.eval()
    inst_wrap = InstancePlaneHeadOnnxWrapper(model.inst_head).eval()

    total_params = sum(p.numel() for p in model.parameters())
    aux_params = sum(p.numel() for p in model.inst_head.aux_head.parameters())
    infer_params = total_params - aux_params

    # Real test batch for realistic parity verification
    test_ds = BaleFrameDataset(os.path.join(ROOT, "data/bale_v13_synth"), split="test", augment=False)
    test_loader = DataLoader(test_ds, batch_size=6, shuffle=False, collate_fn=collate_frame_batch)
    real_batch = next(iter(test_loader))
    real_img = real_batch["images"][:1].to(device)

    # Export ImageEncoder (static 1x3x360x640)
    enc_onnx = os.path.join(ROOT, "checkpoints/m1_image_encoder.onnx")
    torch.onnx.export(
        img_enc, (real_img,), enc_onnx,
        opset_version=17, dynamo=False,
        input_names=["image"], output_names=["feat_map"],
    )
    enc_ops = get_onnx_ops(enc_onnx)

    # Export InstancePlaneHead (dynamic batch B on instances)
    head_onnx = os.path.join(ROOT, "checkpoints/m1_instance_head.onnx")
    B_dummy = 4
    with torch.no_grad():
        dummy_feat = img_enc(real_img)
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
    in_names = ["feat_map", "pt_feat", "pt_uv_grid", "pt_valid", "roi_grid", "roi_mask", "R_frustum", "r_c", "z_init"]
    out_names = ["n_cam", "z_c", "p_c", "valid_logit"]
    dyn_axes = {k: {0: "batch_inst"} for k in in_names[1:] + out_names}

    torch.onnx.export(
        inst_wrap, dummy_inputs, head_onnx,
        opset_version=17, dynamo=False,
        input_names=in_names, output_names=out_names, dynamic_axes=dyn_axes,
    )
    head_ops = get_onnx_ops(head_onnx)
    all_ops = sorted(set(enc_ops) | set(head_ops))

    enc_macs = estimate_macs(img_enc, (real_img,))
    head_macs_b1 = estimate_macs(inst_wrap, tuple(x[:1] if i > 0 else x for i, x in enumerate(dummy_inputs)))

    print(f"Infer params: {infer_params:,} (pruned aux_head: {aux_params:,})")
    print(f"MACs: ImageEncoder={enc_macs/1e9:.3f} GMACs | InstanceHead(B=1)={head_macs_b1/1e6:.2f} MMACs")
    print("ImageEncoder ONNX ops:", enc_ops)
    print("InstanceHead ONNX ops:", head_ops)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    enc_sess = ort.InferenceSession(enc_onnx, providers=providers)
    head_sess = ort.InferenceSession(head_onnx, providers=providers)
    print("ORT active providers (enc):", enc_sess.get_providers())

    # Disable TF32 briefly for exact FP32 parity verification against ORT
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with torch.no_grad():
        pt_feat_map = img_enc(real_img).cpu().numpy()
    ort_feat_map = enc_sess.run(None, {"image": real_img.cpu().numpy()})[0]
    enc_max_diff = float(np.max(np.abs(pt_feat_map - ort_feat_map)))

    # Latency benchmark (standard CUDA fast path)
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
    torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    enc_fp16_model = FrustumDenseFusionPlaneNet(img_ch=32, pt_ch=12, pretrained=False, include_aux=True).to(device)
    enc_fp16_model.load_state_dict(ckpt["state_dict"])
    enc_fp16_model.eval().half()
    img_fp16 = real_img.half()

    enc_fp32_ms = bench_torch(lambda: img_enc(real_img))
    enc_fp16_ms = bench_torch(lambda: enc_fp16_model.img_backbone(img_fp16))
    enc_ort_ms = bench_ort(enc_sess, {"image": real_img.cpu().numpy()})

    # Tile real test instances up to 16
    n_avail = len(real_batch["z_init"])
    rep = (16 + n_avail - 1) // n_avail

    def get_real_slice(key: str, B: int) -> torch.Tensor:
        t = real_batch[key]
        tiled = t.repeat((rep,) + (1,) * (t.ndim - 1))
        return tiled[:B].to(device)

    batch_bench = {}
    for B in [1, 4, 8, 16]:
        pt_f = get_real_slice("pt_feat", B)
        uv_g = get_real_slice("pt_uv_grid", B)
        pt_v = get_real_slice("pt_valid", B)
        rg = get_real_slice("roi_grid", B)
        rm = get_real_slice("roi_mask", B)
        R_fr = get_real_slice("R_frustum", B)
        rc = get_real_slice("r_c", B)
        zi = get_real_slice("z_init", B)

        with torch.no_grad():
            pt_outs = inst_wrap(dummy_feat, pt_f, uv_g, pt_v, rg, rm, R_fr, rc, zi)

        feed = {
            "feat_map": pt_feat_map,
            "pt_feat": pt_f.cpu().numpy(),
            "pt_uv_grid": uv_g.cpu().numpy(),
            "pt_valid": pt_v.cpu().numpy(),
            "roi_grid": rg.cpu().numpy(),
            "roi_mask": rm.cpu().numpy(),
            "R_frustum": R_fr.cpu().numpy(),
            "r_c": rc.cpu().numpy(),
            "z_init": zi.cpu().numpy(),
        }
        ort_outs = head_sess.run(None, feed)
        max_diffs = {name: float(np.max(np.abs(p.cpu().numpy() - o))) for name, p, o in zip(out_names, pt_outs, ort_outs)}
        vp_pt = 1.0 / (1.0 + np.exp(-pt_outs[3].cpu().numpy()))
        vp_ort = 1.0 / (1.0 + np.exp(-ort_outs[3]))
        max_diffs["valid_prob"] = float(np.max(np.abs(vp_pt - vp_ort)))

        assert max_diffs["n_cam"] < 1e-3 and max_diffs["z_c"] < 1e-3 and max_diffs["p_c"] < 1e-3 and max_diffs["valid_prob"] < 1e-3, (
            f"Parity failure B={B}: {max_diffs}"
        )

        head_fp32_ms = bench_torch(lambda: inst_wrap(dummy_feat, pt_f, uv_g, pt_v, rg, rm, R_fr, rc, zi))
        with torch.amp.autocast("cuda", dtype=torch.float16):
            head_fp16_ms = bench_torch(lambda: inst_wrap(dummy_feat.half(), pt_f.half(), uv_g.half(), pt_v.half(), rg.half(), rm.half(), R_fr, rc, zi))
        head_ort_ms = bench_ort(head_sess, feed)

        batch_bench[str(B)] = {
            "parity_max_diff": {k: round(v, 7) for k, v in max_diffs.items()},
            "head_torch_fp32_ms": round(head_fp32_ms, 3),
            "head_torch_fp16_ms": round(head_fp16_ms, 3),
            "head_ort_ms": round(head_ort_ms, 3),
            "total_torch_fp32_ms": round(enc_fp32_ms + head_fp32_ms, 3),
            "total_torch_fp16_ms": round(enc_fp16_ms + head_fp16_ms, 3),
            "total_ort_ms": round(enc_ort_ms + head_ort_ms, 3),
        }

    report = {
        "total_params": total_params,
        "infer_params": infer_params,
        "pruned_aux_params": aux_params,
        "encoder_gmacs": round(enc_macs / 1e9, 4),
        "head_b1_mmacs": round(head_macs_b1 / 1e6, 2),
        "encoder_onnx_ops": enc_ops,
        "head_onnx_ops": head_ops,
        "unique_ops": all_ops,
        "encoder_parity_max_diff": enc_max_diff,
        "encoder_torch_fp32_ms": round(enc_fp32_ms, 3),
        "encoder_torch_fp16_ms": round(enc_fp16_ms, 3),
        "encoder_ort_ms": round(enc_ort_ms, 3),
        "ort_providers": enc_sess.get_providers(),
        "by_batch_size": batch_bench,
    }
    out_path = os.path.join(ROOT, "results/onnx_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== ONNX PARITY & RTX 4090 LATENCY BENCHMARK ===")
    print(f"Encoder (1x3x360x640): Torch FP32={report['encoder_torch_fp32_ms']} ms | FP16={report['encoder_torch_fp16_ms']} ms | ORT={report['encoder_ort_ms']} ms | max_diff={enc_max_diff:.2e}")
    for B, d in batch_bench.items():
        pd = d["parity_max_diff"]
        print(
            f"  B={B:>2}: Total FP32={d['total_torch_fp32_ms']:.3f} ms | FP16={d['total_torch_fp16_ms']:.3f} ms | "
            f"ORT={d['total_ort_ms']:.3f} ms | diff(n={pd['n_cam']:.2e}, z={pd['z_c']:.2e}, vp={pd['valid_prob']:.2e})"
        )


if __name__ == "__main__":
    main()
