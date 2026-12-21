# Cotton Bale Instance Plane Regression (`cotton_plane_reg`)

> **新手 / 零基础同学请直接看这里 → [零基础保姆级上手教程（TUTORIAL_BEGINNER.md）](TUTORIAL_BEGINNER.md)**（只需拿到 500 帧数据集压缩包，复制粘贴 5 步命令即可完成环境配置、一键数据准备、训练、评测与浏览器可视化）。

面向夹抱车（Cotton Clamp Forklift）的**棉包主体操作面三维平面直接回归与可微几何求解**代码库，兼容 **v1.3 棉包主体平面融合标注规范**，全部推理模块仅使用标准 **ONNX Opset-17 / TensorRT** 原生算子（零 SVD / Eigh / Inverse），面向 Jetson Orin 等车载域控实时部署。

![V3-MH Multi-Hypothesis Consensus IRLS vs RANSAC-3D](docs/summary_v3_mh_vs_ransac.png)

---

## 1. 算法演进与核心架构（推荐入口：`M1_v3_mh_irls_ctx`）

输入单帧 RGB 图像（`640×360`）、实例分割掩码（`masks/*_inst.png`）与同步标定的前向激光点云（`pcd/*.pcd`），输出每个棉包实例的相机系单位法向量 $\hat{n}$（$n_z < 0$ 指向传感器）、2D EDT 掩码中心射线深度 $\hat{Z}_c$（平面锚点 $\hat{P}_c = \hat{Z}_c \cdot r_c$）及有效面置信度 `valid_logit`。

| 代际 | 模型文件 | 核心机制 | 特点 |
| :--- | :--- | :--- | :--- |
| **v1** | `src/models/plan2_models.py` | ResNet18-FPN + 视锥 256 点逐点 DenseFusion + 黑盒 MLP 解耦回归 | 基础端到端框架，但纯 MLP 回归连续法向有约 `3°–4°` 底噪 |
| **v2** | `src/models/plan2_v2_models.py` | 逐点语义权重 + 单步可微闭式 2×2 **WLS** + 包间自注意力 `Ctx` | 引入闭式几何求解，但单步软权重仍易受高杠杆离群点干扰 |
| **v3** | `src/models/plan2_v3_irls.py` | 3 步可微 **IRLS**（Cauchy² 残差核 `3.5cm → 2.0cm`）+ 修复 `SmoothL1` 深度损失量级 + 残差感知门控 | 干净棉包与暗库精度大幅提升，但斜视角下遇到 25%–40% 深处背景点时单初始化易锁死局部极小 |
| **v3-MH（主推）** | `src/models/plan2_v3_mh_irls.py` | **33 组确定性多假设共识投票**（13 组结构子集 + 20 组局部 3 点极小假设）+ 2 步闭式 **IRLS** + 包间上下文 `Ctx` + 自适应门控 $\alpha$ | **全指标首次反超 RANSAC-3D**：同时兼具 RANSAC 的全局抗斜视角背景杂点能力、语义抗 >50% 翘袋能力与 `3.4 ms` 确定性 ONNX 实时性 |

---

## 2. 实测基准结果（严格按 Episode 零泄漏隔离）

训练数据为 100% 实采（严格来自 500 帧中的 **7 个训练 episode**，去重独立帧 `339` 帧；验证集 `60` 帧 / 2 eps；测试集全程零参与训练与选模）：

| 模型 / 基线 | `vendor500` 留出 101 帧（2,288 包）<br>法向均值 (P50 / P95) · 深度 MAE (P50) | `curated_daylight` 30 帧（含 96 破包）<br>法向 / 深度 / 有效面 AUROC | `dark99` 暗库零样本 25 帧<br>法向 (P95) / 深度 / `bp50` | 重度翘袋合成集 70 帧（零合成微调）<br>法向 (P95) / 深度 |
| :--- | :---: | :---: | :---: | :---: |
| **`M1_v3_mh_irls_ctx`（融合输出，推荐）** | **`4.83°`** (`2.67°` / **`12.61°`**) · **`14.7 mm`** (**`4.3 mm`**) | `1.66°` (`<5° 97.7%`) / `5.3 mm` / **`0.9403`** | `2.32°` (`8.32°`) / `3.7 mm` / `10.3 mm` | **`2.71°`** (**`11.99°`**) / **`15.4 mm`** |
| `M1_v3_mh_irls_ctx`（纯 IRLS 支路） | `5.34°` (`2.76°` / `14.35°`) · **`13.4 mm`** (**`4.2 mm`**) | **`1.37°`** (`<5° 98.7%`) / **`3.7 mm`** / `0.9403` | **`1.20°`** (**`4.59°`**) / **`3.0 mm`** / **`8.6 mm`** | `4.65°` (`37.45°`) / `14.9 mm` |
| `Old V3`（单初始化 IRLS） | `5.32°` (`3.02°` / `15.89°`) · `17.0 mm` (`4.5 mm`) | `2.15°` (`<5° 91.2%`) / `5.1 mm` / `0.9467` | `2.97°` (`9.20°`) / `3.9 mm` / `12.0 mm` | `2.47°` (`11.18°`) / `13.0 mm` |
| `RANSAC-3D`（传统几何基线） | `6.13°` (`2.81°` / `19.18°`) · `15.8 mm` (`4.8 mm`) | `1.33°` (`<5° 96.4%`) / `3.2 mm` / `0.4948` | `1.19°` (`4.67°`) / `2.8 mm` / `9.1 mm` | `7.43°` (`75.89°`) / `44.1 mm` |

- **单文件 ONNX Opset-17 部署实测（RTX 4090, ORT CUDA, `M=12` 包/帧）**：
  - `m1_v3_mh_irls_ctx_image_encoder.onnx`：`2.67 MB`，`0.71 ms`
  - `m1_v3_mh_irls_ctx_instance_head.onnx`：`4.41 MB`，`2.68 ms`
  - 整帧总耗时 **`3.40 ms`**（约 294 FPS），FP32 数值最大绝对误差 **`4.77e-6`**，0 点空掩码安全通过。

---

## 3. 目录结构

```text
cotton_plane_reg/
├── src/
│   ├── geometry.py                     # EDT 锚点、针孔射线 r_c、局部视锥旋转 R_frustum、v1.3 二进制 PCD 读写
│   ├── dataset.py                      # v1.3 通用数据集基类（前景鲁棒 z_init、12 维二阶几何特征、8x8 RoI 网格）
│   ├── real_dataset.py                 # CuratedBaleDataset（暗库光度增强 + 半合成稀疏/翘袋/穿透增强 + 掩码监督）
│   ├── losses.py                       # v1 平面回归与辅助分割损失
│   └── models/
│       ├── ransac_baselines.py         # RANSAC-3D / RANSAC-Vertical 传统基线
│       ├── plan2_models.py             # v1: M1 (Frustum-DenseFusion-PlaneNet) / M2 / M3
│       ├── plan2_v2_models.py          # v2: 单步可微 WLS + 包间上下文
│       ├── plan2_v3_irls.py            # v3: 3 步可微 IRLS + SmoothL1 深度损失修复
│       └── plan2_v3_mh_irls.py         # v3-MH (主推): 33 假设共识 + 2 步 IRLS + 上下文 + ONNX Wrapper
├── scripts/
│   ├── recenter_vendor_labels.py       # 外包标注“贴前外沿”系统偏置的门控逐包沿法向中位数居中脚本
│   ├── train_v3_irls.py                # 训练 v3 (3 步 IRLS)
│   ├── train_v3_mh_irls.py             # 微调 v3-MH (33 假设共识 IRLS，主推)
│   ├── train_vendor500_pure_real.py    # 纯真实 raw vs recentered 从零 A/B 对照训练
│   ├── eval_v3_mh_irls.py              # 4 测试集统一评测（vs Old V3 / RANSAC-3D）
│   ├── export_and_vis_v3_mh_irls.py    # 单文件 ONNX Opset-17 导出、FP32 校验、时延测速与离线网页可视化
│   ├── train_v2_ablation.py / eval_v2_ablation.py  # v2 消融实验脚本
│   └── train.py / generate_bale_dataset.py         # v1 合成集生成与训练脚本
├── tests/
│   ├── test_v3_mh_irls.py              # 零外部数据依赖的 V3-MH 求解器与 ONNX 自检单测（推荐首跑）
│   └── test_geometry.py                # 基础几何与真机 PCD 读写测试
├── docs/
│   └── summary_v3_mh_vs_ransac.png     # 4 测试集基准对比图
├── requirements_minimal.txt            # 跨平台精简依赖（推荐新机器使用）
└── requirements.txt                    # RTX 4090 + CUDA 12.8 精确锁版本清单
```

---

## 4. 环境安装与快速验证（给新上手同学）

### 4.1 创建 Conda 环境
```bash
conda create -n plane_reg python=3.10 -y
conda activate plane_reg

# 1. 按本机显卡驱动安装对应 CUDA 版本的 PyTorch（示例为 CUDA 12.4，可根据 nvidia-smi 调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. 安装其余依赖
pip install -r requirements_minimal.txt
```
> 若与开发机同为 RTX 4090 + CUDA 12.8，也可参考 `requirements.txt` 中的完整版本。

### 4.2 一键环境自检（无需下载任何数据集，5 秒跑完）
```bash
python tests/test_v3_mh_irls.py
```
正常输出应包含 `clean_41deg`、`outliers_25pct`、`oblique_bg_40pct`、`bulge_55pct_sem`、`zero_point_safety` 及 `single-file ONNX Opset-17 parity` 全部 `[PASS]`。

---

## 5. 数据集目录规范（不包含在 Git 仓库内）

数据、权重与评测产物均已加入 `.gitignore`。从课题组服务器获取数据包后，放到仓库根目录 `data/` 下（大原图可直接软链避免重复占用空间）：

```text
data/
├── vendor_batch1_500_recentered/   # 500 帧实采人工标注（居中版，339 训 / 60 验 / 101 测）
│   ├── calib/camera_lidar_calib.json
│   ├── images/frame_XXXXXX.png     # 1920x1080 已去畸变 RGB（可软链）
│   ├── masks/frame_XXXXXX_inst.png # uint8 实例掩码，像素值 = obj_id + 1（0 为背景）
│   ├── pcd/frame_XXXXXX.pcd        # 二进制 PCD：FIELDS x y z intensity point_label point_instance_id
│   ├── labels/frame_XXXXXX.json    # v1.3_label JSON（含 plane_normal, depth_point, valid, label_tier）
│   └── splits.json                 # 按 source_episode 严格隔离的 train / val / test 划分
├── vendor_batch1_500_shared/
│   └── recenter_audit.csv          # 用于训练期过滤残差 >30mm / 点数 <15 的极少量脏例
├── real_v13_curated/               # 自审实采子集（含 200 个同 train episode 的 valid=0 负样本 + dark99 暗库）
└── bale_v13_synth/                 # 合成重度翘袋集（仅作测试或可选生成：python scripts/generate_bale_dataset.py）
```

> **重要提醒**：
> 1. `src/dataset.py` 读取的逐点语义标签（`-1` 背景 / `0` 翘袋 / `1` 主体）来自 **`pcd/*.pcd` 中的 `point_label` 字段**，组装新批次数据时务必同步更新二进制 PCD 而非只替换 JSON。
> 2. 监督深度 `z_c_gt` 直接取 `depth_point` 变换到相机系后的 Z 值，因此新批次入库时需将 `depth_point` 沿各自原平面无损投影到 `640×360` 2D EDT 掩码中心射线 $r_c$ 上（不改变 3D 平面方程）。
> 3. **严禁跨 episode 混分训练/测试集**：同一采集 episode 的连续帧高度相似，必须整段 episode 整体划入 `train`、`val` 或 `test`。

### 清理新批次外包标注的“贴前外沿”偏置
若后续批次外包交付的 3D 平面仍习惯性贴在点云最前外沿，可直接运行：
```bash
python scripts/recenter_vendor_labels.py \
  --zip-path /path/to/vendor_delivery.zip \
  --out-dir /path/to/output_labels \
  --min-body-pts 15
```
脚本会保持原压缩包只读不动，输出 `labels_raw/`、`labels_recentered/` 及逐实例审计表 `recenter_audit.csv`。

---

## 6. 训练、评测与 ONNX 导出命令

### 6.1 纯真实数据 A/B 对照训练（从 ImageNet ResNet18 起步，不依赖预训练权重）
```bash
python scripts/train_vendor500_pure_real.py --epochs 50 --batch-size 4 --lr-bb 2e-4 --lr-head 1e-3 --seed 42
```

### 6.2 推荐主线：训练 V3 IRLS 与 V3-MH 多假设共识模型
```bash
# 1. 训练 M1_v3_irls_ctx（若有 checkpoints_v2/M1_v2_wls_best.pt 自动热启动；35 轮，RTX 4090 约 9 分钟）
python scripts/train_v3_irls.py --epochs 35 --batch-size 4 --lr-bb 8e-5 --lr-head 2.5e-4 --seed 42

# 2. 端到端微调 M1_v3_mh_irls_ctx（33 假设共识 + 2 步 IRLS，25 轮约 6.5 分钟）
python scripts/train_v3_mh_irls.py --epochs 25 --batch-size 4 --lr-bb 3e-5 --lr-head 1.5e-4 --neg-valid-weight 12.0 --seed 42
```

### 6.3 四测试集统一评测（vs RANSAC-3D）
```bash
python scripts/eval_v3_mh_irls.py
# 结果输出至 results_v3_mh_irls/eval_v3_mh_irls.json
```

### 6.4 导出单文件 ONNX Opset-17、校验 FP32 精度并生成离线网页可视化
```bash
NVIDIA_TF32_OVERRIDE=0 python scripts/export_and_vis_v3_mh_irls.py
# 导出权重：checkpoints_v3_mh_irls/m1_v3_mh_irls_ctx_{image_encoder,instance_head}.onnx
# 离线网页：results_v3_mh_irls/vis/index.html（用浏览器直接打开）
```

---

## 7. 车载 / C++ ONNX 推理接口速览

推理分为两阶段（每帧只跑 1 次图像编码器，再按当前帧棉包数 `M` 批量跑 1 次实例头）：
1. **Stage 1 (`m1_v3_mh_irls_ctx_image_encoder.onnx`)**
   - 输入：`image` `[1, 3, 360, 640]`（RGB，ImageNet 均值方差归一化）
   - 输出：`feat_img` `[1, 32, 90, 160]`
2. **Stage 2 (`m1_v3_mh_irls_ctx_instance_head.onnx`)**
   - 输入：`feat_inst [M, 32, 90, 160]`、`pt_feat [M, 256, 12]`、`pt_uv_grid [M, 256, 1, 2]`、`pt_valid [M, 256]`、`roi_grid [M, 8, 8, 2]`、`roi_mask [M, 1, 8, 8]`、`R_frustum [M, 3, 3]`、`r_c [M, 3]`、`z_init [M]`
   - 输出：`n_cam [M, 3]`（单位法向，$n_z < 0$）、`z_c [M]`（米）、`valid_logit [M]`、`alpha [M]`
   - 还原 3D 锚点：$\hat{P}_c = \hat{Z}_c \cdot r_c$，再用外参 $T_{\text{cam}\to\text{lidar}}$ 转回雷达/车体系即可。
   - **部署阈值建议**：`valid_logit` 经 Sigmoid 后的有效面判别阈值建议在目标场景验证集上按需标定（当前实采 34:1 正负样本比下 AUROC 为 `0.94`，直接用 `0.5` 偏宽松，调高至 `0.85–0.92` 可显著压低破包误放行率）。
