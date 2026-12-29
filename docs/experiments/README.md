# 实验记录（Transformer / DETR 改进线）

> 完整方案分析见工作区 `output/棉包平面回归_Transformer-DETR改进方案.md`（§6 实验记录表）。
> 这里留一份仓库内可随分支一起走的总账。测试集固定为 `vendor_batch1_500_recentered` 的 101 帧 test（同评测口径），
> 权重在 `checkpoints_v3_mh_irls/`（`.gitignore` 忽略，不入库），评测 JSON 在 `results_v3_mh_irls/`。

## 分支

| 分支 | 内容 |
|---|---|
| `main` | 基线 M1_v3_mh_irls_ctx |
| `p0-cross-attention` | P0：跨模态交叉注意力（点云 Q → RoI 8×8 网格 K/V） |
| `p1-decoder-fusion` | P1：点云 token 全局自注意力 + 2 层实例 decoder（WLS 摘要当 K/V 条件） |
| `p2-learned-plan-query` | P2：可学习 plan query（K=16 个 query 代替 33 个手工假设 + Hungarian 匹配） |
| `p0p1-combo` | P0+P1 同时开（`--use-cross-attn --use-point-sa --ctx-layers 2`） |
| `p3-outlier-pairwise-ranking` | 离群点 pairwise ranking 实验（w_outlier 之后；只约束权重相对次序，见 LOG.md） |
| `p4-robust-kernel-solver` | 求解器鲁棒核（huber/tukey，不碰 weight_head；见 LOG.md P4） |

## 测试集结果（101 帧，n_reg=2284）

| 模型 | 法向均值 | P50 | P95 | <3° | z MAE | valid_f1 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
|---|---|---|---|---|---|---|---|---|---|---|
| 基线 M1 | 5.37° | 2.72° | 15.78° | 54.8% | 16.04mm | 0.9945 | 0.7623 | 0.6665 | 0.8290 | 0.6211 |
| P0 | 4.87° | 2.73° | 13.84° | 54.7% | 16.17mm | 0.9985 | 0.7196 | 0.6956 | 0.8395 | 0.6024 |
| P1 | 4.90° | 2.76° | 13.92° | 54.7% | 15.90mm | 0.9985 | 0.7703 | 0.6709 | 0.8631 | 0.6552 |
| P2 | 7.45° | 3.71° | 28.04° | 42.2% | 18.40mm | 0.9989 | 0.7211 | 0.7180 | 0.7914 | 0.5315 |
| P0P1 | 4.90° | 2.71° | 12.92° | 55.4% | 15.90mm | 0.9991 | 0.8021 | 0.6918 | 0.8490 | 0.6414 |
| P0P1 + tukey 核 c1.5（不重训） | 4.84° | 2.64° | 13.10° | 56.4% | 15.80mm | 0.9991 | 0.8021 | 0.6918 | 0.8490 | 0.6414 |
| P0P1 + huber 核重训（c1.5） | 5.58° | 3.46° | 14.28° | 43.2% | 17.68mm | 0.9987 | 0.6755 | 0.7432 | 0.8050 | 0.4867 |

> 离群点四条路线（w_thr 推理硬剔除 / w_outlier 训练压 0 / w_rank 排序 / P4 求解器鲁棒核）结论一致：都不如 P0P1 基线，**均不采用**；详见 LOG.md。上表 tukey c1.5 在法向均值/z/bp50 上略好 0.06°/0.14mm/0.2，但 P95 反升 0.18°、bad 组占比 23.7% 不变，属噪声量级。

## P0+P1（`p0p1-combo`）

- 做法：P0 与 P1 两个开关同时开（`--use-cross-attn --use-point-sa --ctx-layers 2`），模型内两者串联：`f_geo` 先过 cross_attn（点←RoI 8×8），再拿结果过 point_sa（点↔点），再接 2 层 decoder。无新代码，只多一个对比脚本。
- 训练：warmstart 自 `M1_v3_mh_irls_ctx_best.pt`，35 轮，~25.7s/轮，best_ep=4（sc 5.798）；EP10–35 在 6.0–8.0 间波动，没再刷新最好。89 个新增参数随机初始化（输出投影零初始化）。
- 权重：`checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_best.pt`；日志 `p0p1_train.log`；history `M1_v3_mh_irls_ctx_p0p1_history.json`。
- 评测：`scripts/eval_p0p1_compare.py`（五方 base/P0/P1/P2/P0P1）→ `results_v3_mh_irls/eval_p0p1_compare.json`。
- ONNX：`checkpoints_v3_mh_irls/p0p1_onnx/`（encoder 2.67MB + head 9.81MB，FP32 parity head 2.86e-06 / enc 5.72e-06，latency M=12 **8.274ms**）；parity JSON `results_v3_mh_irls/onnx_v3_mh_parity_p0p1.json`；可视化 `results_v3_mh_irls/vis/index.html`（101 帧）。导出命令 `export_and_vis_v3_mh_irls.py --tag p0p1 --use-cross-attn --use-point-sa --ctx-layers 2`。带 tag 的导出目录互相隔离（`<tag>_onnx/`），不再覆盖基线/P1 的 ONNX。
- 结论：**多项第一**——P95 12.92°（五方最低，比 P0 13.84 又降 0.92°）、valid_auroc 0.8021（五方最高，比 P1 0.7703 +0.032）、valid_f1 0.9991（最高）、<3° 55.4%（最高）、z 15.90mm（与 P1 并列最好）。法向均值 4.90° 与 P0/P1 持平（没叠加成 4.4°）。pt_w_auroc 0.6918 介于 P0 0.6956 和 P1 0.6709 之间（不如 P0）。
- 解读：P1 的“有效/无效判别 + 实例 decoder”与 P0 的“跨模态逐点权重”在 valid_auroc 上正向叠加（0.7703→0.8021），长尾 P95 也更低（两种机制互补，兜住了不同难例）；但法向均值没继续降，说明 −0.5° 那部分收益两者重叠（都来自同一批“点看图像”信息）。
  
## P0（`p0-cross-attention`，提交 f5a6881）

- 模块：`CrossModalCrossAttention`（`src/models/plan2_v3_mh_irls.py`）；开关 `--use-cross-attn --tag p0`。
- 训练：warmstart 自 `M1_v3_mh_irls_ctx_best.pt`，35 轮，25s/轮，best_ep=15（sc 5.748）。
- 权重：`checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0_best.pt`；日志 `p0_train.log`。
- 评测：`scripts/eval_p0_compare.py` → `results_v3_mh_irls/eval_p0_compare.json`。
- ONNX：head 4.6MB，latency M=12 6.967ms。
- 结论：法向 −0.50°、P95 −1.94°、pt_w_auroc +0.029；深度基本不动。

## P1（`p1-decoder-fusion`，提交 91f32c8 + 1196a07）

- 模块：`PointTokenSelfAttention` + `InstanceDecoderBlock`；开关 `--use-point-sa --ctx-layers 2 --tag p1`。
- 训练：warmstart 自 `M1_v3_mh_irls_ctx_best.pt`，35 轮，25.6s/轮，best_ep=3（sc 6.162）。
- 权重：`checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p1_best.pt`；日志 `p1_train.log`。
- 评测：`scripts/eval_p1_compare.py` → `results_v3_mh_irls/eval_p1_compare.json`。
- ONNX：head 9.61MB，latency M=12 8.356ms（`--tag p1 --use-point-sa --ctx-layers 2`）。
- 结论：法向/深度≈P0（z 最好 15.90mm），valid_auroc 最高 0.7703，但 pt_w_auroc 仅 +0.004。

## P2（`p2-learned-plan-query`，提交 c57f7a4 + 5ea7264）

- 模块：`LearnedPlanQuerySolver`（`src/models/plan2_v3_mh_irls.py`）替换 `DifferentiableMultiHypIRLSSolver`。K=16 个可学习 query 方向 `query_dirs`（3 维单位向量，Fibonacci 球面初始化）+ 每 query 一个 `kappa`（初值 0）；权重场 `w_t(n) = w_sem(n) * exp(kappa_t * (rel_dir · q_dir_t))`，每个 query 做 1 次闭式 WLS + 1 步 IRLS 得假设平面；下游 consensus 打分 / softmax 赢家 / 2 步 IRLS 抛光与手工版完全一致（输出键同名同义）。训练期 `gt_plane` 传入 → `query_gt_cost` (M,K) → `compute_p2_query_matching_loss` 用匈牙利匹配（K×K 重复列取最优行）对匹配 query 的 `query_probs` 做 `-log(prob)`（w_query=0.5）。
- 开关：`--use-learned-query --k-queries 16 --tag p2`。
- 训练：warmstart 自 `M1_v3_mh_irls_ctx_best.pt`，35 轮，~25s/轮，best_ep=10（sc 6.353）；EP10 之后曲线波动大（EP20 7.34、EP35 6.76）。
- 权重：`checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p2_best.pt`；日志 `p2_train.log`。
- 评测：`scripts/eval_p2_compare.py`（四方对比 base/P0/P1/P2）→ `results_v3_mh_irls/eval_p2_compare.json`。
- 单测：`tests/test_p2_learned_query.py`（solver 前向/梯度、gt_cost、ONNX 单文件 opset-17 导出 + ORT parity 5.96e-08）。
- 结论：**明显变差**。法向 7.45°（P95 28.04°，<3° 仅 42.2%）、z 18.4mm；但 pt_w_auroc **0.7180 四方最高**、valid_f1 0.9989 最高。valid_auroc 0.7211 与 P0 相当（低于基线 0.7623/P1 0.7703），body_w/nonbody_w 降到 0.7914/0.5315（四方最差）。原因猜测：kappa 全 0 起步时 16 个 query 完全等价（权重场全是 w_sem），可学习先验丢失了手工 33 假设的方向覆盖（尤其异常/翘包方向）；Query matching 只监督 `query_probs` 选对 query，没有把 query 的方向往"真值法向"直接拉（只有 WLS 残差间接管）。K=16 也比 33 少一半。

## P0/P1/P2/P0P1 五方对比表（同口径，101 帧，n_reg=2284）

| 模型 | 法向均值 | P50 | P95 | <3° | z MAE | valid_f1 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
|---|---|---|---|---|---|---|---|---|---|---|
| 基线 M1 | 5.37° | 2.72° | 15.78° | 54.8% | 16.04mm | 0.9945 | 0.7623 | 0.6665 | 0.8290 | 0.6211 |
| P0 | 4.87° | 2.73° | 13.84° | 54.7% | 16.17mm | 0.9985 | 0.7196 | 0.6956 | 0.8395 | 0.6024 |
| P1 | 4.90° | 2.76° | 13.92° | 54.7% | 15.90mm | 0.9985 | 0.7703 | 0.6709 | 0.8631 | 0.6552 |
| P2 | 7.45° | 3.71° | 28.04° | 42.2% | 18.40mm | 0.9989 | 0.7211 | 0.7180 | 0.7914 | 0.5315 |
| P0P1 | 4.90° | 2.71° | 12.92° | 55.4% | 15.90mm | 0.9991 | 0.8021 | 0.6918 | 0.8490 | 0.6414 |

## 离群点剔除试验（推理期硬剔除 w_thr，2026-12-29）

- 动机：离群点（背景/穿透，`point_label=-1`）拖长尾（bad 组 25.5% 实例 7.75°/p95 37°），试"低权重点置零"能否降长尾。
- 实现：两个 solver 的 `__init__` 加 `w_thr=0.0`；forward 里 `w_sem = sigmoid(wl32)*pv32` 后，`w_thr>0` 时 `< w_thr` 的点权重置 0，并保留 `w_sem` 最大的 3 个点做保底。默认 0.0 = 关闭。推理时设 `model.inst_head.wls_solver.w_thr = thr`。
- 扫描：`scripts/scan_w_thr.py` → `results_v3_mh_irls/w_thr_scan.json`（thr ∈ 0.0/0.1/…/0.7）。
- 结果（P0P1，101 帧）：

  | w_thr | 法向均值 | P95 | z MAE | bad 组均值/P95 | 保留点 | 被剔离群 |
  |---|---|---|---|---|---|---|
  | 0.00 | 4.90° | 12.92° | 15.94mm | 7.77° / 36.9° | 100% | 0% |
  | 0.20 | 4.87° | 12.68° | 16.01 | 7.63 / 35.3 | 96% | 15% |
  | 0.30 | 4.86° | 12.75° | 16.19 | 7.68 / 35.4 | 93% | 22% |
  | 0.50 | 4.93° | 13.29° | 16.67 | 7.76 / 36.2 | 87% | 34% |
  | 0.70 | 5.11° | 14.65° | 18.08 | 8.08 / 35.1 | 77% | 50% |

- **结论：不采用**。收益仅噪声级（均 4.86°−0.04°、P95 12.68°−0.24°），z 单调变差（15.94→18.08）；根因是**离群点里 66.8% 的权重本身 ≥0.5（bad 组实例 94.7%）**，权重头没把离群点判低，所以阈值砍的是"卡在阈值附近"的点（主体也中枪，drop_body 到 11%）。`w_thr` 开关保留但默认关闭，不影响现有结果。
- 后续方向：训练期让权重头把离群点打低（对 `|d|>0.05m` 点额外压 w），而不是推理期硬阈值。
- 完整时间线见 `docs/experiments/LOG.md`。

## 离群点 pairwise ranking（`p3-outlier-pairwise-ranking`，2026-12-29，失败）

- 动机：w_outlier 把权重压 0 连主体点一起压平。改做**只约束相对次序**的 pairwise ranking（离群点权重排名 < 主体点）。
- 实现：`compute_v3_irls_loss(..., w_rank=0.0, rank_margin=0.5)`；主体点 `aux_lbl==2` 与离群点 `aux_lbl==0 & |d_gt|>0.05m` 两两 hinge `max(0, margin - (logit_body - logit_outlier))`。训练参数 `--w-rank / --rank-margin`。默认 0 关闭。
- 训练：`--w-rank 0.5 --rank-margin 0.5 --tag p0p1_rk`（warmstart 自 P0P1，P0P1 开关全开，35 轮，best_ep=29, sc 6.164）→ `checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_rk_best.pt`。
- 结果（101 帧）：

  | 模型 | 法向均值 | P95 | z MAE | bp50 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
  |---|---|---|---|---|---|---|---|---|
  | P0P1 基线 | 4.90° | 12.92° | 15.94 | 15.4 | 0.8021 | 0.6918 | 0.849 | 0.641 |
  | P0P1_rk | 5.04° | 13.67° | 15.08 | 16.2 | 0.6567 | 0.8069 | 0.828 | 0.465 |

- **结论：不采用**。pt_w_auroc +0.115（0.69→0.81）、bad 组 25.6%→13.0%、Q4 的 P95 38.98→32.27°，但 good 组 3.72→4.35°、valid_auroc −0.145、法向/P95 仍不如基线。rank 损失经 `weight_head` 的共享特征回传，连带把 valid 头与法向回归带偏。
- **三次离群点尝试（w_thr / w_outlier / w_rank）结论一致**：都改不动整体指标，根因是动了 `weight_head` 的共享表示。再试应换路线：求解器里用鲁棒核或独立的权重重加权模块。详见 `docs/experiments/LOG.md`。

## 求解器鲁棒核（`p4-robust-kernel-solver`，2026-12-29，失败）

- 动机：前三次离群点尝试都动了 `weight_head` 的共享表示。本轮**不碰 weight_head、不改训练损失**，只在求解器 IRLS 的闭式抛光里换核函数。
- 实现：`src/models/plan2_v3_mh_irls.py` 新增 `_robust_kernel(u, kernel, c)`：`cauchy`（基线，`1/(1+u^2)^2`，c=1 与原式等价）/ `huber`（u≤c 取 1 否则 c/u）/ `tukey`（u<c 时 `(1-(u/c)^2)^2`，≥c 置 0）。两个求解器（`DifferentiableMultiHypIRLSSolver`、`LearnedPlanQuerySolver`）的 2 步 IRLS 改为 `robust_iters` 次循环（默认 2、同基线）；核参数走环境变量 `CP_RL_{KERNEL,ITERS,S1,S2,C}`，构造参数同名透传，ckpt 记录这些值。默认 `cauchy` 时与前版**逐位一致**（单测已验）。
- 训练：`--robust-kernel huber --robust-c 1.5 --tag p0p1_hub`（warmstart 自 P0P1，35 轮，best_ep=12, val n=4.77, sc 5.668），权重 `checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_hub_best.pt`。
- 评测：`scripts/eval_rk_compare.py` → `results_v3_mh_irls/eval_p0p1_rk_compare.json`；不重训核参数扫描 → `results_v3_mh_irls/rk_env_scan.json`。

  | 模型 | 法向均值 | P95 | z MAE | bp50 | valid_auroc | pt_w_auroc |
  |---|---|---|---|---|---|---|
  | P0P1 基线 | **4.90°** | **12.92°** | 15.94 | 15.4 | **0.8021** | 0.6918 |
  | P0P1_hub 重训 | 5.58° | 14.28° | 17.68 | 17.3 | 0.6755 | 0.7432 |
  | P0P1 + huber c1.0（不重训） | 5.95° | 15.07° | 17.38 | 16.4 | 0.8025 | 0.6918 |
  | P0P1 + tukey c1.5（不重训） | 4.84° | 13.10° | 15.80 | 15.2 | 0.8021 | 0.6918 |

- **结论：不采用**。huber 无论 c 何值、重训与否都全面变差（放宽离群权重指数反而让 outliers 重新影响 WLS）；tukey c1.5 只有 −0.06° 的均值/深度微动，P95 反升、valid_auroc/权重指标不变、bad 组占比 23.7% 不动，属噪声量级。四次离群点尝试共同指向：**问题不在求解器权函数（Cauchy^2 已压得很狠），而在 weight_head 对车身/背景点的语义判别本身**——要动需从输入/特征/标签侧补可分性。

## 训练期离群点权重抑制（w_outlier，2026-12-29，失败）

- 动机：因果链同上——权重头没把离群点判低（66.8% 权重≥0.5）→ 在训练损失里对“真离群点”额外加 BCE 压权重到 0。
- 实现：`compute_v3_irls_loss(..., w_outlier=0.0)`（默认 0 关闭）；`w_outlier>0` 时对 `aux_lbl==0 & |d_gt|>0.05m` 的点加一项 `BCE(pt_weight_logit, 0)`。训练脚本 `--w-outlier`。对比脚本 `scripts/eval_ow_compare.py` → `results_v3_mh_irls/eval_p0p1_ow_compare.json`。
- 结果（P0P1 架构，warmstart 自 P0P1，35 轮）：

  | 模型 | 法向均值 | P95 | z MAE | bp50 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
  |---|---|---|---|---|---|---|---|---|
  | P0P1 基线 | 4.90° | 12.92° | 15.94 | 15.4 | 0.8021 | 0.6918 | 0.849 | 0.641 |
  | ow 1.0 | 6.23° | 22.40° | 15.65 | 19.2 | 0.6919 | 0.8235 | 0.769 | 0.327 |
  | ow 0.3 | 5.80° | 19.86° | 15.55 | 18.4 | 0.7146 | 0.7943 | 0.782 | 0.393 |

- **结论：不采用**。pt_w_auroc 确实升了（0.69→0.82/0.79），但代价是**主体点权重也被压平**（body_w 0.85→0.77/0.75）、good 组从 3.7° 涨到 4.6°/5.0°、valid_auroc 掉 0.09~0.11、法向/P95 全面变差。`w_outlier` 参数保留默认 0（关闭），不影响现有结果。
- 与 w_thr（推理期硬剔除）结论一致：单纯“压离群权重”不解决问题；下一步可试排名损失（只要求离群 w < 主体 w 的相对次序）或鲁棒核，而不是一刀切压到 0。详见 `docs/experiments/LOG.md`。

## 复现命令（全部要套 `systemd-run --user --wait --pipe -q bash -c 'cd ... && ...'`）

```bash
# 训练
python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 2 --use-cross-attn --tag p0 \
  --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt
# 训练（P2）
python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 2 --use-learned-query --k-queries 16 --tag p2 \
  --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt
# 训练（P0+P1 组合）
python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 2 --use-cross-attn --use-point-sa --ctx-layers 2 \
  --tag p0p1 --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt
# 评测（各自分支）
python scripts/eval_p0_compare.py    # P1: eval_p1_compare.py  P2: eval_p2_compare.py  五方: eval_p0p1_compare.py
# ONNX 导出（P0P1）
python scripts/export_and_vis_v3_mh_irls.py --tag p0p1 --use-cross-attn --use-point-sa --ctx-layers 2
# P4 求解器鲁棒核（huber 重训；tukey 可直接在 P0P1 权重上套，不重训）
python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 4 --use-cross-attn --use-point-sa --ctx-layers 2 \
  --robust-kernel huber --robust-c 1.5 --tag p0p1_hub \
  --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_best.pt
python scripts/eval_rk_compare.py      # → eval_p0p1_rk_compare.json（含 base / hub / 不重训 tukey c1.5）
```
