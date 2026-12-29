# 实验日志（按时间倒序，最新在上）

> 每次做实验/改代码/导出 ONNX 都在这里记一条：日期、分支、干了什么、命令、结果、结论。
> 数值口径统一用 test 101 帧（n_reg=2284，`vendor_batch1_500_recentered`）。
> 详细方案与对比表见 `docs/experiments/README.md`。

---

## 2026-12-29 · P4 求解器鲁棒核（分支 `p4-robust-kernel-solver`，不碰 weight_head，失败但有信息）

- **分支隔离**：新建分支 `p4-robust-kernel-solver`（从 `p3-outlier-pairwise-ranking` 切出），代码 `a8dd220`；实验代码/结果只在本分支。
- **动机**：前三次（w_thr 推理期硬剔除 / w_outlier 训练期压 0 / w_rank 排序）都因动了 `weight_head` 的共享表示而失败。本轮**完全不改 `weight_head`、不改训练损失**，只在求解器的 IRLS 闭式抛光里换鲁棒核：
  - `plan2_v3_mh_irls.py` 新增 `_robust_kernel(u, kernel, c)`：`cauchy`（基线，`1/(1+u^2)^2`，c=1 与原式等价）/ `huber`（u≤c 取 1，否则 c/u）/ `tukey`（u<c 时 `(1-(u/c)^2)^2`，≥c 直接 0 硬拒绝）。
  - 两个求解器（`DifferentiableMultiHypIRLSSolver`、`LearnedPlanQuerySolver`）的 2 步 IRLS 抛光改为循环 `robust_iters` 次（默认 2，与基线一致），每步 `w = w_sem * kernel(r/sigma)`，`sigma` 第 1 步用 `sigma1`(0.028)、后续用 `sigma2`(0.018)。
  - 核参数不进 state_dict，走环境变量 `CP_RL_{KERNEL,ITERS,S1,S2,C}`（`_rl_num/_rl_str`，不存在时回退构造参数）；`FrustumDenseFusionPlaneNetV3MH` / `InstancePlaneHeadV3MH` / 训练脚本加 `--robust-kernel --robust-iters --robust-sigma1 --robust-sigma2 --robust-c`；ckpt 元数据记录这些值。
  - **等价性验证**（`/tmp/test_p4.py`）：默认 cauchy 构造 + 环境变量切 cauchy 与基线 `n_cam` **逐位相等**；huber/tukey 生效（同权重下 max|Δn| 0.065/0.032）。
- **训练**：`--use-cross-attn --use-point-sa --ctx-layers 2 --robust-kernel huber --robust-c 1.5 --tag p0p1_hub --init-from ...p0p1_best.pt`，35 轮，best_ep=12（val n=4.77, sc=5.668），之后 val n 一路升到 6.8（过拟合迹象）；权重 `checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_hub_best.pt`，日志 `p0p1_hub_train.log`。
- **测试集（101 帧，n_reg=2284，`scripts/eval_rk_compare.py` → `results_v3_mh_irls/eval_p0p1_rk_compare.json`）**：

  | 模型 | 法向均值 | P50 | P95 | <3° | z MAE | bp50 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
  |---|---|---|---|---|---|---|---|---|---|---|
  | P0P1 基线 | **4.90°** | 2.71° | **12.92°** | 55.4% | **15.94** | **15.4** | **0.8021** | 0.6918 | 0.849 | 0.641 |
  | P0P1_hub（重训） | 5.58° | 3.46° | 14.28° | 43.2% | 17.68 | 17.3 | 0.6755 | 0.7432 | 0.805 | 0.487 |

- **不重训的环境变量扫描**（在 P0P1 权重上直接套核，`/tmp/scan_rk_env.py` → `results_v3_mh_irls/rk_env_scan.json`）：

  | 核 | 法向 | P95 | z | bp50 | valid_auroc | 备注 |
  |---|---|---|---|---|---|---|
  | huber c=1.0 | 5.95° | 15.07° | 17.38 | 16.4 | 0.8025 | c 越小越好但仍远差于基线 |
  | huber c=1.5 | 6.28° | 16.31° | 18.33 | 17.0 | 0.8025 | |
  | huber c=2.0 / 3.0 | 6.56° / 6.98° | 17.04° / 17.74° | 19.2 / 20.6 | 17.6 / 18.5 | 0.8025 | 单调更差 |
  | **tukey c=1.0 / 1.5** | **4.84~4.85°** | 13.10° | 16.36 / 15.80 | 15.9 / 15.2 | 0.8021 | 与 c=1.5 已收敛（1/2/3 步相同），<3° 56.4% |
  | tukey c=2.0 | 4.90° | 12.99° | 15.55 | 14.9 | 0.8023 | z/bp50 最优但法向回到基线 |
  | tukey c=3.0 | 5.08° | 13.03° | 15.50 | 15.0 | 0.8025 | |
  | huber/tukey iters=3 | 与 iters=2 相同 | — | — | — | — | IRLS 2 步已收敛，步数不是因素 |

- **bad/good 组诊断**（`/tmp/tuk_diag.py`，bad = 该帧 bg 权重均值 > body 权重均值）：
  - 基线：bad 23.7%，bad 均值 8.15°/P95 39.33°，good 3.89°/9.85°；
  - tukey c1.5：bad 23.7%（**占比没降**），bad 8.11°/39.22°、good 3.82°/9.82°——只是整体轻微挪动（均值 −0.06°），**bad 组占比和长尾 P95 基本没动**；tukey c2.0：bad P95 反而 40.56°。
- **结论：不采用 huber；tukey 至多算噪声级小收益，不值得单独出分支推广**。
  1. huber（理论上“离群线性”最温和）**无论 c 怎么调、重训与否都全面变差**，重训（5.58°）甚至不如直接套核（6.28°）——说明把 outliers 的权重从 ~u^-4 放宽到 ~u^-1 会让它们在 WLS 里重新获得影响力，且这个影响**不是**靠训练能补回来的。
  2. tukey 硬拒绝在 c=1.5 时法向 −0.06°、P95 反而 +0.18°、z −0.14mm、bp50 −0.2，**都在噪声量级**；且 bad 组占比 23.7% 纹丝不动 → 它只是把“已经不到 c·σ 的点”截掉，并没有改变 bad 组的样本构成（那批是**权重头给的权重不对**，不是残差大的点）。
  3. **共同结论（四次离群点尝试：w_thr / w_outlier / w_rank / 鲁棒核）**：
     - 问题**不在求解器那一步的权函数**，而在 `weight_head` 对“车身/夹臂/背景穿透点”的语义判别本身（离群点 66.8% 权重 ≥0.5，bad 组 94.7%）；求解器侧的 Cauchy 核已把 fit 之外的几何离群压得足够狠（指数 4 次方）；
     - 权重头**无监督地**不认为那些点是离群——它看到的是“颜色像棉包/位置不突兀”的点。要动，需要的是**输入侧/特征侧的可分性**（更多负样本、更明确的离群标签、或用第二模态判别“这是车身”），而不是事后压权重。
- **代码保留**：核开关默认 `cauchy`（=基线行为，逐位不变），不影响任何现有训练/推理/ONNX 导出；`CP_RL_*` 环境变量只在需要复现扫描时设。

---

## 2026-12-29 · P3 pairwise ranking 离群点权重（分支 `p3-outlier-pairwise-ranking`，失败）

- **分支隔离**：新建分支 `p3-outlier-pairwise-ranking`（从 `p0p1-combo` fed27e7 切出），本实验所有代码改动/结果只在这个分支上。
- **动机**：w_outlier 把权重压 0 会把主体点也带平。改做 pairwise ranking——只约束相对次序（离群点权重排名应低于主体点），不压绝对值。
- **实现**：`compute_v3_irls_loss` 新增 `w_rank=0.0, rank_margin=0.5`；对每个实例，主体点 `aux_lbl==2` 与 真离群点 `aux_lbl==0 & |d_gt|>0.05m` 两两配对，hinge 损失 `max(0, margin - (logit_body - logit_outlier)).mean()`；训练脚本加 `--w-rank / --rank-margin`。`w_rank=0` 时 total 与原来完全一致（3.4410 已验证）。
- **训练**：`--w-rank 0.5 --rank-margin 0.5 --tag p0p1_rk`，warmstart 自 P0P1，P0P1 开关全开，35 轮，best_ep=29（val n=5.29, sc=6.164）。权重 `checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_rk_best.pt`，日志 `p0p1_rk_train.log`。
- **测试集（101 帧，n_reg=2284）**：

  | 模型 | 法向均值 | P95 | z MAE | bp50 | <3° | valid_auroc | pt_w_auroc | body_w | nonbody_w |
  |---|---|---|---|---|---|---|---|---|---|
  | P0P1 基线 | **4.90°** | **12.92°** | 15.94 | **15.4** | **55.4%** | **0.8021** | 0.6918 | 0.849 | 0.641 |
  | P0P1_rk | 5.04° | 13.67° | **15.08** | 16.2 | 54.0% | 0.6567 | **0.8069** | 0.828 | 0.465 |

  bad 组占比 25.6%→13.0%，Q4（离群占比最高 25%）P95 38.98°→32.27°；但 good 组 3.72→4.35°/P95 9.34→10.51，valid_auroc −0.145。
- **结论：不采用**。pt_w_auroc +0.115（接近 w_outlier 1.0 的 0.82）、z 略好（−0.86mm），但 valid_auroc 大跌、good 组变差、法向与 P95 仍不如基线。原因：rank 损失经 `weight_head` 的共享特征 `f_fused` 回传到整网表示，连带把 valid 头和法向回归带偏。
- **三次离群点尝试的总结**（w_thr 推理期硬剔除 / w_outlier 训练期压 0 / w_rank 排序）：都让“离群点 vs 主体点”的权重区分度变好或有害无益，但**没有任何一次让整体指标（法向/P95/valid_auroc）变好**。共同根因：所有改法都动到 `weight_head` 的共享特征/尺度，连累 valid 头与法向回归。若再试，建议不碰 `weight_head`，改在求解器里加鲁棒核（Huber/Tukey 重加权，IRLS 已有）或在 `wls_solver` 输入处对点权做独立的重加权模块。

---

## 2026-12-29 · 训练期离群点权重抑制（w_outlier，两次尝试都失败）

- **背景**：上一轮推理期硬剔除（w_thr）无效，诊断显示离群点 66.8% 本身权重 ≥0.5（bad 组 94.7%），权重头没把离群点判低。于是改在训练期让权重头把离群点压到 0。
- **代码**：`compute_v3_irls_loss` 加 `w_outlier: float = 0.0`（默认关，不影响现有结果）；当 `w_outlier>0` 时，对 `aux_lbl==0` 且到 GT 平面距离 `|d|>0.05m` 的点额外加一项 BCE（目标 0）压 `pt_weight_logit`。训练脚本加 `--w-outlier`。新增对比脚本 `scripts/eval_ow_compare.py`。
- **训练**（均 warmstart 自 P0P1，P0P1 开关全开，35 轮，~25.7s/轮）：
  - `--w-outlier 1.0 --tag p0p1_ow`：best_ep=25（val n=5.29, sc=6.191）
  - `--w-outlier 0.3 --tag p0p1_ow03`：best_ep=15（val n=4.89, sc=5.770）
- **测试集（101 帧，n_reg=2284）**：

  | 模型 | 法向均值 | P95 | z MAE | bp50 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
  |---|---|---|---|---|---|---|---|---|
  | P0P1 基线 | **4.90°** | **12.92°** | 15.94mm | 15.4 | **0.8021** | 0.6918 | 0.849 | 0.641 |
  | ow 1.0 | 6.23° | 22.40° | 15.65 | 19.2 | 0.6919 | **0.8235** | 0.769 | 0.327 |
  | ow 0.3 | 5.80° | 19.86° | **15.55** | 18.4 | 0.7146 | 0.7943 | 0.782 | 0.393 |

- **诊断**：
  - 目标确实部分达成：pt_w_auroc 0.692→0.824（ow1.0）/0.794（ow0.3），bg 权重均值 0.64→0.33/0.36，权重头“学会区分”了。bad 组占比 25.6%→13.3%（ow1.0）→17.2%（ow0.3）。
  - 但整体全面变差：法向均值 +0.9~1.3°，P95 +7~9.5°；**good 组也从 3.72° 涨到 4.62°/5.00°（P95 9.34→11.5/15.2）**；valid_auroc 掉 0.09~0.11；bp50 15.4→18.4/19.2。
  - 权重分布：body 权重均值 0.848→0.766/0.750，body 里 ≤0.05 的从 0.3% 升到 2.9%——损失把**主体点也压平了**；0.3 版本下 bad 组反而从 7.77 涨到 8.98（压的不对路）。剩余 bad 组误差更差（ow1.0 bad 组 16.4°/P95 77°）。
  - 机制猜测：one-size-fits-all 的 BCE 压 `w=0` 会把权重分布整体拉低、打乱 WLS 拟合；`valid_auroc` 依赖 `wls_out` 的 `inlier_ratio` 等统计会随之失真。
- **结论：不采用**。两个强度（0.3 / 1.0）都变差；`w_outlier` 参数保留在代码里（默认 0.0 关闭，不影响任何现有结果）。推理期硬剔除与训练期压权重两条路都没走通。
- **下一步候选（未做）**：① 只在**权重排序**上做文章（如 pairwise ranking 损失：离群点 w 应低于主体点 w 的排名，而不是统一压 0）；② 对 `w_sem` 做**相对归一化/尺度不变**的约束，避免全局拉低；③ 直接在求解器里用**离群点鲁棒核**（Huber/Tukey 重加权，IRLS 已在做）而不是学习权重。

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
