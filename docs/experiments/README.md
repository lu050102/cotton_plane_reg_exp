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
| `p2-learned-plan-query` | P2：可学习 plan query（K 个 query 代替 33 个手工假设 + Hungarian 匹配，进行中） |

## 测试集结果（101 帧，n_reg=2284）

| 模型 | 法向均值 | P50 | P95 | <3° | z MAE | valid_f1 | valid_auroc | pt_w_auroc | body_w | nonbody_w |
|---|---|---|---|---|---|---|---|---|---|---|
| 基线 M1 | 5.37° | 2.72° | 15.78° | 54.8% | 16.04mm | 0.9945 | 0.7623 | 0.6665 | 0.8290 | 0.6211 |
| P0 | 4.87° | 2.73° | 13.84° | 54.7% | 16.17mm | 0.9985 | 0.7196 | 0.6956 | 0.8395 | 0.6024 |
| P1 | 4.90° | 2.76° | 13.92° | 54.7% | 15.90mm | 0.9985 | 0.7703 | 0.6709 | 0.8631 | 0.6552 |
| P2 | — | — | — | — | — | — | — | — | — | — |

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

## 复现命令（全部要套 `systemd-run --user --wait --pipe -q bash -c 'cd ... && ...'`）

```bash
# 训练
python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 2 --use-cross-attn --tag p0 \
  --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt
# 评测
python scripts/eval_p0_compare.py
```
