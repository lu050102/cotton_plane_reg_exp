# 给师兄的阅读指南（仓库导读）

> 仓库：`lu050102/cotton_plane_reg_exp`（私有）。上传时间 2026-12-29。
> 默认分支 `main` 是 12-21 的基线版本；**今天（12-29）的内容在分支 `p4-robust-kernel-solver` 上**（网页左上角分支下拉可切换，或直接看分支链接）。

## 1. 今天做了什么、结论是什么

- **主结论（推荐）**：P0+P1 组合模型（`p0p1-combo` 分支，权重 `checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_best.pt`）仍是当前最佳基线。test 101 帧：法向均值 **4.90°**、P95 **12.92°**、z MAE **15.9mm**、valid_f1 0.9991、valid_auroc **0.8021**（原始基线 M1 为 5.37°/15.78°/16.04mm/0.7623）。
- **离群点剔除（怕车身/夹臂点云影响平面拟合）：四条路线都不采用**（分支隔离、都有日志）：
  1. 推理期硬阈值 `w_thr`（`p0p1-combo`，提交 2285d81）：收益噪声级（最好 4.86°），z 单调变差。
  2. 训练期额外压离群权重 `w_outlier=0.3/1.0`（`p0p1-combo`，提交 fed27e7）：pt_w_auroc 升到 0.82，但主体权重被带平，法向 6.23°/5.80°，P95 22.4°/19.9°。
  3. pairwise ranking `w_rank`（`p3-outlier-pairwise-ranking`，提交 ee788b6）：5.04°/P95 13.67°，valid_auroc 掉到 0.657。
  4. 求解器内鲁棒核 Huber/Tukey（`p4-robust-kernel-solver`，提交 a8dd220/39d2199）：Huber 越调越差（重训 5.58°，不重训 c=1.0 也 5.95°）；Tukey c=1.5 不重训 4.84° 但 P95 反升 13.10°、bad 组占比不变（噪声级）。
- **共同根因**：离群点 66.8% 的权重本身 ≥0.5（bad 组实例 94.7%），权重头没把它们判低；求解器已有 Cauchy² 核压得够狠。要动需从输入/特征/标签侧提高车身点的可分性，而不是事后压权重。

详细数据、分支隔离记录、复现命令看：
- 分支实验总账：[`docs/experiments/README.md`](docs/experiments/README.md)（分支表 + 结果表 + 各实验小节 + 复现命令）
- 按时间倒序实验日志：[`docs/experiments/LOG.md`](docs/experiments/LOG.md)

## 2. 各分支一览（每个实验一个分支）

| 分支 | 内容 | 关键提交 | 对应权重（`checkpoints_v3_mh_irls/`） |
|---|---|---|---|
| `main` | 基线 M1_v3_mh_irls_ctx | f4af35c | `M1_v3_mh_irls_ctx_best.pt` |
| `p0-cross-attention` | P0 跨模态交叉注意力（点 Q → RoI 8×8 K/V） | f5a6881 | `..._p0_best.pt`（+ `p0_onnx/`） |
| `p1-decoder-fusion` | P1 点自注意力 + 2 层实例 decoder | 1196a07 | `..._p1_best.pt` |
| `p2-learned-plan-query` | P2 K=16 可学习 plan query + Hungarian 匹配 | 8255ed4 | `..._p2_best.pt`（+ `p2_onnx/`） |
| `p0p1-combo` | P0+P1 同时开（当前推荐）+ w_thr / w_outlier 实验 | fed27e7 | `..._p0p1_best.pt`（+ `p0p1_onnx/`）、`..._ow`、`..._ow03` |
| `p3-outlier-pairwise-ranking` | P3 离群点 pairwise ranking 损失 | ee788b6 | `..._p0p1_rk_best.pt` |
| `p4-robust-kernel-solver` | P4 求解器鲁棒核（不碰 weight_head）+ **今天全部权重/结果/日志产物** | 39d2199 + 产物提交 | `..._p0p1_hub_best.pt` 等全部权重、ONNX、评测 JSON |

产物都放在 `p4-robust-kernel-solver` 分支的 `checkpoints_v3_mh_irls/`（约 136MB：`.pt` 权重、ONNX、history、训练日志）与 `results_v3_mh_irls/`（评测 JSON + `vis/` 可视化，打开 `vis/index.html` 可看逐帧对比图）。

## 3. 关于原始数据（不在本仓库）

- `data/`（约 2.1GB，含 500 帧交付数据及其标注）属于**课题组/交付数据**，体积大且有对外分享限制，**没有上传到 GitHub**，仍只保留在本地。
- 如果师兄需要数据来训练/复现，请**走课题组内部渠道**（组内网盘/硬盘/交付原包 `天津大学&整数智能-棉包平面融合标注第一批数据交付文件-26.12.19.zip`）获取，拿到后：
  1. 解压 zip 后按仓库脚本准备数据（`python scripts/prepare_from_vendor_zip.py --zip-path <交付zip路径>`）；
  2. 目录应出现 `data/vendor_batch1_500_recentered/`（含 `splits.json`，train 339 / val 60 / test 101 帧）；
  3. 不需要 `data/real_v13_curated` 时，训练脚本会自动进入纯 500 帧独立模式。
- **只看结果、跑推理**：不用原始数据。权重和 ONNX 都在仓库里，直接加载即可。

## 4. 环境 & 快速复现

- 环境：conda `plane_reg`（Python 3.10，torch cu128），依赖见 `requirements.txt`。
- 训练 P0P1：
  ```bash
  python scripts/train_v3_mh_irls.py --epochs 35 --use-cross-attn --use-point-sa --ctx-layers 2 \
    --tag p0p1 --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt
  ```
- 训练 P4 鲁棒核示例：`... --robust-kernel huber --robust-c 1.5 --tag p0p1_hub --init-from checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_p0p1_best.pt`
- 评测（需原始数据在 `data/vendor_batch1_500_recentered`）：
  `python scripts/eval_p0p1_compare.py` / `eval_ow_compare.py` / `eval_rk_compare.py`（都在 `scripts/` 下，分支对应各自实验）
- ONNX 导出：`python scripts/export_and_vis_v3_mh_irls.py --tag p0p1 --use-cross-attn --use-point-sa --ctx-layers 2`
