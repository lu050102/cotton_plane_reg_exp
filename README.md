# Plan-2 Instance Plane Direct Regression Reproduction (`Frustum-DenseFusion-PlaneNet`)

Isolated Conda reproduction of **Plan-2 (Instance Plane Direct Regression)** on `yunyi_4090` (`NVIDIA GeForce RTX 4090`), aligned with **v1.2/v1.3 Cotton-Bale Fusion Annotation Specification** and constrained for **200 TOPS (Jetson AGX Orin / TensorRT 10)** onboard deployment.

## 1. Environment & Isolation

Created in dedicated Conda environment `plane_reg` (`/home/adminroot/miniconda3/envs/plane_reg`), leaving all existing environments and `~/Desktop/yunyi/clamp_car` untouched:

```bash
conda activate plane_reg
cd ~/Desktop/yunyi/plane_reg_repro
```

Verified stack (`env_info.txt`):
- Python `3.10.22`, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`
- ONNX `1.23.2`, ONNXRuntime-GPU `1.23.2` (`CUDAExecutionProvider`, `TensorrtExecutionProvider`)
- GPU: `NVIDIA GeForce RTX 4090` (24 GB)

## 2. Repository Structure

```text
plane_reg_repro/
├── src/
│   ├── geometry.py                 # EDT argmax anchor, unnormalized pinhole ray r_c, R_frustum, Gram-Schmidt basis, v1.3 PCD I/O
│   ├── dataset.py                  # Unified v1.3 loader (robust foreground z_init, 12-ch 2nd-order geom + intensity + EDT, 8x8 RoI grid)
│   ├── losses.py                   # Masked normal cosine+L1, Huber depth, PlaneRCNN body-point geo, class-balanced valid BCE, train-only aux CE
│   └── models/
│       ├── ransac_baselines.py     # RANSAC-Vertical (2D XZ) & RANSAC-3D
│       └── plan2_models.py         # M1 (Frustum-DenseFusion-PlaneNet), M2 (RGB-XYZD-RoI), M3 (Frustum-PointNet+SA), ONNX wrapper
├── scripts/
│   ├── generate_bale_dataset.py    # 450-frame (90 stacks x 5 views) v1.3 dataset anchored on real calib
│   ├── verify_dataset.py           # Exact Pc = Zc * rc, normal orientation, residual & bulge verification
│   ├── train.py                    # 50-epoch training with differential LR for pretrained 2D backbone
│   ├── evaluate.py                 # Stratified test benchmark & plots
│   ├── export_and_bench.py         # ONNX opset-17 export (aux pruned), op audit, parity & RTX 4090 latency
│   └── eval_real_episode.py        # Zero-shot evaluation & visual overlays on 99 real clamp_agv_old_01 frames
├── tests/
│   └── test_geometry.py            # Geometry & real PCD unit tests
├── data/bale_v13_synth/            # 450 frames (train=310, val=70, test=70; 40% sparse / 60% dense; 2,135 instances)
├── checkpoints/                    # Best checkpoints, training histories, m1_image_encoder.onnx & m1_instance_head.onnx
└── results/                        # benchmark_summary.json, onnx_benchmark.json, real_eval_summary.json, plots/, real_vis/
```

## 3. Reproduction Commands

```bash
conda activate plane_reg
cd ~/Desktop/yunyi/plane_reg_repro

# 1. Geometry & real PCD unit tests
python tests/test_geometry.py

# 2. Generate & verify 450-frame v1.3 dataset
python scripts/generate_bale_dataset.py
python scripts/verify_dataset.py

# 3. Train baselines & Plan-2 models (50 epochs)
python scripts/train.py --epochs 50 --batch-size 8

# 4. Stratified evaluation & plots
python scripts/evaluate.py

# 5. Export ONNX (opset 17, aux pruned), verify parity & benchmark RTX 4090 latency
python scripts/export_and_bench.py

# 6. Zero-shot evaluation on real 99-frame delivery episode
python scripts/eval_real_episode.py
```

## 4. Held-Out Test Benchmark (`data/bale_v13_synth`, 70 frames / 335 instances)

### Overall Metrics
| Method | Normal Mean / P50 / P95 (deg) | Depth MAE / P50 / P95 (mm) | Body Check (mm) | `valid` AUROC / F1 |
|---|---|---|---|---|
| `RANSAC-Vertical` | 4.45 / 3.17 / 11.79 | 28.41 / 3.91 / 137.63 | 31.35 | 0.8123 / 0.8624 |
| `RANSAC-3D` | 7.70 / 0.17 / 77.84 | 26.64 / 2.31 / 133.34 | 23.80 | 0.7994 / 0.8628 |
| `M3` (`Frustum-PointNet+SA`, 3D-only) | 2.48 / 1.42 / 10.46 | 7.03 / 4.35 / 22.39 | 11.92 | 1.0000 / 1.0000 |
| `M2` (`RGB-XYZD-RoI`, 2D-only) | 5.46 / 4.34 / 13.41 | 20.25 / 11.92 / 65.08 | 32.08 | 1.0000 / 1.0000 |
| `M1_no_aux` (DenseFusion w/o aux) | 3.36 / 2.39 / 10.95 | 7.94 / 5.88 / 24.19 | 14.82 | 0.9999 / 0.9953 |
| **`M1` (`Frustum-DenseFusion-PlaneNet`)** | **2.80 / 1.98 / 8.18** | **7.39 / 5.68 / 20.93** | **13.19** | **1.0000 / 1.0000** |

### Per-Condition Breakdown (`Normal Mean / Depth MAE`)
| Method | `normal` | `protruding_bag` | `torn_flat` | `tilted` | `sparse_occluded` |
|---|---|---|---|---|---|
| `RANSAC-Vertical` | 2.06° / 1.92 mm | 7.88° / 101.41 mm | 1.81° / 4.35 mm | 5.83° / 7.35 mm | 3.92° / 3.84 mm |
| `RANSAC-3D` | 0.10° / 1.83 mm | 10.75° / 96.52 mm | 0.25° / 4.19 mm | 0.09° / 1.96 mm | 45.05° / 9.26 mm |
| `M3` (3D-only) | 0.76° / 3.38 mm | 2.02° / 10.90 mm | 1.78° / 5.02 mm | 3.67° / 7.79 mm | 6.99° / 9.52 mm |
| `M2` (2D-only) | 3.39° / 6.30 mm | 4.41° / 40.79 mm | 4.77° / 33.02 mm | 9.71° / 14.72 mm | 6.65° / 8.78 mm |
| `M1_no_aux` | 1.62° / 4.28 mm | 2.67° / 9.31 mm | 2.32° / 7.39 mm | 5.55° / 12.86 mm | 6.99° / 6.70 mm |
| **`M1` (Ours)** | **1.38° / 4.36 mm** | **2.07° / 9.59 mm** | **2.12° / 6.22 mm** | **4.24° / 9.82 mm** | **6.66° / 7.82 mm** |

## 5. ONNX Export, Operator Audit & RTX 4090 Latency

- **Inference Parameters**: `1,236,806` (training-only `aux_head` `16,707` params pruned at export)
- **Compute**: `ImageEncoder (1x3x360x640) = 4.730 GMACs`, `InstanceHead (B=1) = 80.14 MMACs`
- **TensorRT 10 Compatibility**: 100% standard ONNX opset-17 ops (`Conv`, `MaxPool`, `Resize`, `GridSample`, `MatMul`, `Softmax`, `ReduceMax`, `ReduceL2`, `Gemm`, etc.) — **zero** KNN, FPS, or `spconv` custom ops.
- **Measured End-to-End Latency on RTX 4090 (`ImageEncoder + InstanceHead`)**:
  - `B = 1`: PyTorch FP32 `1.280 ms` | FP16 `1.444 ms` | ORT-GPU `1.124 ms` (parity diff: `n=4.80e-5, z=2.41e-5, valid_prob=5.00e-7`)
  - `B = 4`: PyTorch FP32 `1.271 ms` | FP16 `1.444 ms` | ORT-GPU `1.153 ms` (parity diff: `n=1.04e-4, z=7.27e-5, valid_prob=3.00e-6`)
  - `B = 8`: PyTorch FP32 `1.303 ms` | FP16 `1.445 ms` | ORT-GPU `1.191 ms` (parity diff: `n=1.31e-4, z=1.24e-4, valid_prob=3.00e-6`)
  - `B = 16`: PyTorch FP32 `1.273 ms` | FP16 `1.447 ms` | ORT-GPU `1.299 ms` (parity diff: `n=1.56e-4, z=1.25e-4, valid_prob=1.40e-4`)

## 6. Zero-Shot Real Episode Evaluation (`clamp_agv_old_01`, 99 frames / 628 instances)

- Evaluated `M1` zero-shot on the unannotated real delivery episode (`prelabels` have `plane_normal = null`):
  - `M1` point-to-plane median residual: `29.92 mm` (`inlier@5cm = 73.79%`), vs `RANSAC-3D` `10.86 mm` (`89.20%`); on 434 clean instances (`RANSAC inlier@3cm >= 80%`), normal agreement is `9.25°` mean (`8.42°` P50).
  - On `frame_000001 obj 4` (containing real background pass-through rays up to `19.1 m`), robust foreground `z_init` keeps `M1` anchor depth locked on the bale at `4.914 m` (`4.897 m` for RANSAC-3D, `5.02°` normal diff).
  - **Observed Sim-to-Real Domain Gap**: Zero-shot `M1` predicts `valid = 1` on only `5.57%` of real instances (while `3D-only M3` predicts `90.0%`), because `ImageBackboneLite` sees out-of-distribution real indoor warehouse lighting/plastic sheen. Fine-tuning `M1` on annotated real v1.3 frames is required before real-vehicle `valid` gating.
