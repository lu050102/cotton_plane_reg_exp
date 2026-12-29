# 实验日志（按时间倒序，最新在上）

> 每次做实验/改代码/导出 ONNX 都在这里记一条：日期、分支、干了什么、命令、结果、结论。
> 数值口径统一用 test 101 帧（n_reg=2284，`vendor_batch1_500_recentered`）。
> 详细方案与对比表见 `docs/experiments/README.md`。

---

## 2026-12-29 · 推理期硬剔除（w_thr）阈值扫描

- **分支**：`p0p1-combo`（在 P0+P1 模型上做，代码改动 `src/models/plan2_v3_mh_irls.py` + 新增 `scripts/scan_w_thr.py`）
- **干了什么**：在 `DifferentiableMultiHypIRLSSolver` 与 `LearnedPlanQuerySolver` 的 `__init__` 加 `w_thr: float = 0.0`；forward 里 `w_sem = sigmoid(wl32) * pv32` 之后：
  若 `w_thr > 0`，把 `w_sem < w_thr` 的点权重置 0（保留 `w_sem` 最大的 3 个点做保底，防全零让 WLS 退化）。默认 0.0 = 关闭，训练与推理默认行为完全不变。推理时设 `model.inst_head.wls_solver.w_thr = thr` 即可生效。
- **扫描命令**：
  ```bash
  systemd-run --user --wait --pipe -q bash -c 'cd /home/lc/桌面/work/cotton_plane_reg && \
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 && \
    python scripts/scan_w_thr.py'
  ```
- **结果**（P0P1 模型，test 101 帧）：写进 `results_v3_mh_irls/w_thr_scan.json`。

  | w_thr | 法向均值 | P95 | z MAE | bad 组（离群权重>主体，n≈534）均值/P95 | 保留点占比 | 被剔离群占比 |
  |---|---|---|---|---|---|---|
  | 0.00 | 4.90° | 12.92° | 15.94mm | 7.77° / 36.9° | 100% | 0% |
  | 0.10 | 4.90° | 12.91° | 15.96 | 7.77 / 36.4 | 98% | 9% |
  | **0.20** | **4.87°** | **12.68°** | 16.01 | 7.63 / 35.3 | 96% | 15% |
  | 0.30 | 4.86° | 12.75° | 16.19 | 7.68 / 35.4 | 93% | 22% |
  | 0.40 | 4.90° | 12.93° | 16.44 | 7.67 / 36.2 | 90% | 28% |
  | 0.50 | 4.93° | 13.29° | 16.67 | 7.76 / 36.2 | 87% | 34% |
  | 0.60 | 5.03° | 14.14° | 17.17 | 8.00 / 37.2 | 82% | 42% |
  | 0.70 | 5.11° | 14.65° | 18.08 | 8.08 / 35.1 | 77% | 50% |

- **结论（不理想，建议不采用）**：
  1. 收益只有噪声级：均值最好 4.86°（thr=0.3，−0.04°），P95 最好 12.68°（thr=0.2，−0.24°），bad 组长尾只差 0.14°~1.6°（p95 36.9→35.3）。
  2. z 误差和 bp50 单调变差（15.94→18.08mm，15.4→17.8mm）；thr≥0.5 后连法向也变差。
  3. 根因（诊断）：**离群点里 66.8% 的权重本身 ≥0.5**（bad 组实例里 94.7%），权重头根本没把这些背景/穿透点判成低权重。硬阈值砍掉的是"恰好卡在阈值附近"的点，主体点也跟着被砍（body_w 0.849→0.822@0.5，drop_body 11%），并没有定向砍到真正拖长尾的那批。
  4. 该开关保留在代码里（默认 0.0 关闭，不影响任何现有结果），但结论是不建议上线；真正要治长尾得让权重头有区分度（见下）。
- **下一步想法**：硬剔除只能在"权重已分对"时有用。要让权重头把车身的背景/穿透点打低，需要训练期的定向监督（离群点 aux label 权重、或在 loss 里对 `|d|>0.05m` 的点额外压 w）而不是推理期阈值。

---

## 2026-12-29 · 离群点诊断（车身/夹臂点云会不会干扰平面）

- **干了什么**：120 帧 train 抽样统计 + 测试集（101 帧，P0P1 模型）验证。
- **训练集诊断**：实例 mask 内 `|d|>0.05m` 离群占比平均 13.6%（P90 27.8%，48.7% 实例 >10%）；`|d|>0.15m` 平均 2.4%。离群点里 82.7% 是 `point_label=-1`（背景穿透），16.5% 是标签 1；离群点分布在图像全图（v 中位 145/360，只有 6% 在底部 25%）——**不是车身区域**。全帧点云背景占 62%，落在实例 mask 内的背景点 median 1146/帧。
- **测试集（P0P1）验证**：2088 个回归实例，整体 4.74°/p95 11.82°/z 14.5mm；**bad 组（wo>wb，n=533，25.5%）7.75°/p95 36.95°/z 24.5mm**；good 组 3.71°/p95 9.23°/z 11.0mm。按离群占比分四档：Q1 3.15°→Q4 8.01°/p95 38.98°/z 25.8mm（单调变差）。注意：按绝对个数 `n_out` 分组不单调（n_out≥40 时 p95 9.71 反而低），要用占比/权重对比分组。
- **结论**：离群点确实拖长尾（Q4 明显），值得处理；但"车"不是主因——离群点遍布全图，是背景穿透。这轮进而尝试了推理期硬剔除（见上一条），结果不理想。

---

## 2026-12-29 · P2 ONNX 导出

- **分支**：`p2-learned-plan-query`（提交 8255ed4）
- **干了什么**：`export_and_vis_v3_mh_irls.py --tag p2 --use-learned-query --k-queries 16` → `checkpoints_v3_mh_irls/p2_onnx/`（encoder 2.67MB + head 4.37MB）。parity head 2.86e-06；latency 6.893ms（五方最快，head 反而最小）。
- **注意**：`--tag` 现写到 `<tag>_onnx/` 子目录，不再覆盖别的模型的 ONNX。

---

## 2026-12-29 · P0+P1 组合训练 + 五方对比

- **分支**：`p0p1-combo`（提交 77e2e4a）
- **干了什么**：`--use-cross-attn --use-point-sa --ctx-layers 2 --tag p0p1` 训练 35 轮（warmstart 自基线，~25.7s/轮，best_ep=4 sc 5.798）；新增 `scripts/eval_p0p1_compare.py` 五方对比。
- **结果**：4.90°/P95 12.92°（五方最低）/<3° 55.4%（最高）/z 15.90mm（并列最好）/valid_f1 0.9991（最高）/valid_auroc 0.8021（最高）/pt_w 0.6918/body_w 0.8490/nonbody_w 0.6414。→ `results_v3_mh_irls/eval_p0p1_compare.json`。
- **ONNX 导出**（同日，提交 0dec5cb）：`--tag p0p1 ...` → `p0p1_onnx/`（encoder 2.67MB + head 9.81MB），parity 2.86e-06，8.274ms。

---

## 2026-12-29 · P2 训练 + 四方对比

- **分支**：`p2-learned-plan-query`（提交 c57f7a4 + 5ea7264 + 0f10c54）
- **干了什么**：K=16 可学习 plan query 替换 33 手工假设 + Hungarian 匹配损失；35 轮训练，best_ep=10 (sc 6.353)。
- **结果**：**明显变差** 7.45°/P95 28.04°/z 18.4mm；但 pt_w_auroc 0.7180（四方最高）、valid_f1 0.9989 最高。`results_v3_mh_irls/eval_p2_compare.json`。

---

## 2026-12-29 · P0 / P1 训练 + 对比

- **P0**（`p0-cross-attention`，f5a6881）：`CrossModalCrossAttention`，35 轮 best_ep=15 → 4.87°/P95 13.84°/z 16.17mm/pt_w 0.6956。ONNX head 4.6MB / 6.967ms。
- **P1**（`p1-decoder-fusion`，91f32c8 + 1196a07）：`PointTokenSelfAttention` + `InstanceDecoderBlock`×2，35 轮 best_ep=3 → 4.90°/P95 13.92°/z 15.90mm/valid_auroc 0.7703（组内最高）。ONNX head 9.61MB / 8.356ms。
- 各分支均有 `scripts/eval_p0_compare.py`、`eval_p1_compare.py` 与对应结果 JSON。
