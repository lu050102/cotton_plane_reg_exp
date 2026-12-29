# 零基础保姆级上手教程（给非计算机背景同学）

这份文档假设你**以前没怎么用过 Linux、命令行、Git、Conda 或深度学习**，照着下面一步步复制粘贴命令，就能从零把棉包三维平面拟合模型跑起来、看到训练曲线和测试可视化网页。

---

## 一、1 分钟先搞懂我们在做什么（不用懂代码）

1. **实际问题**：无人夹抱车去夹棉花包时，需要知道眼前每一个棉包的正面朝向（法向量）和离车多远（深度）。
2. **我们有什么输入**：
   - 一张相机拍的**彩色照片（`.png`）**；
   - 激光雷达扫出来的**三维点云（`.pcd`）**——可以理解成几万个带 `(x, y, z)` 坐标的立体小点；
   - 2D 分割掩码（把照片里每个棉包抠出来编上号）。
3. **为什么不直接用传统拟合（RANSAC）**：
   - 棉包表面经常有**破损、塑料袋翘起（翘袋）**，或者斜着看时掩码边缘会混进后方缝隙点；传统几何拟合容易贴到翘袋或杂点上。
   - 我们的模型（`M1_v3_mh_irls_ctx`）先让神经网络同时看照片和点云，判断“哪些激光点属于平整棉包主体、哪些是翘袋/杂点”，再用多假设几何求解算出精准平面。
4. **看结果时只要盯住两个最直观的指标**：
   - **法向误差（单位：度 `°`，越小越好）**：预测的棉包朝向和人工标准答案差了几度，一般 `< 5°` 算合格、`< 3°` 很好。
   - **深度误差（单位：毫米 `mm`，越小越好）**：预测的棉包距离和标准答案差了几毫米，一般 `< 20 mm`（2 厘米）算合格。

---

## 二、几个会反复遇到的名词（30 秒速查）

| 词                      | 意思（大白话）                                                                                                 |
| :--------------------- | :------------------------------------------------------------------------------------------------------ |
| **终端 / 命令行**           | 黑框输命令的地方（Windows 用 **Anaconda Prompt** 或 **PowerShell**；Linux/Ubuntu 按 `Ctrl+Alt+T` 打开）。                |
| **Git / `git clone`**  | 从 GitHub 网站把整套代码一次性下载到本地电脑的工具。                                                                          |
| **Conda 虚拟环境**         | 给本项目单独隔出一个“软件房间”（叫 `plane_reg`），里面装的 Python 包不会跟你电脑其他软件冲突。**每次新开终端都要先 `conda activate plane_reg` 进房间**。 |
| **GPU / CUDA**         | 独立显卡（NVIDIA，如 3060/4060/4090）用来加速训练；没有 NVIDIA 显卡也能跑但会非常慢。                                               |
| **Epoch（轮数）**          | 把全部训练数据完整学一遍叫 1 个 epoch；一般训 35 轮，4090 上只要约 8 分钟。                                                        |
| **train / val / test** | **训练集（339 帧）**&#x7528;来学习；**验证集（60 帧）**&#x6BCF;轮考试挑最好的权重；**测试集（101 帧）**&#x5168;程藏起来，最后才拿来考最终成绩。         |
| **ONNX**               | 把训练好的 PyTorch 模型导成通用格式，方便以后直接部署到实车域控（C++ / TensorRT）上跑。                                                 |

---

## 三、第 0 步：检查电脑硬件 & 装好基础软件（只需做一次）

### 1. 检查有没有 NVIDIA 显卡

打开终端，输入下面这行按回车：

```bash
nvidia-smi
```

- **正常情况**：会弹出一张表格，右上角写着 `CUDA Version: 12.x`（或 `11.8`），左下角写着显卡型号（如 `RTX 4090` / `RTX 3090` / `RTX 4060`）。记下右上角的 **CUDA 版本号**。
- **如果提示“不是内部或外部命令”**：说明这台电脑没有 NVIDIA 独立显卡（或没装驱动），建议连课题组 Linux GPU 服务器跑，不要在纯 CPU 笔记本上硬训。

### 2. 安装 Git 和 Miniconda（如果电脑上还没有）

- **Linux 服务器**：通常已经装好 `git` 和 `conda`，在终端分别输入 `git --version` 和 `conda --version` 验证，有版本号输出就能跳过安装。
- **Windows 电脑**：
  1. 下载安装 **Git for Windows**：<https://git-scm.com/downloads（一路默认> Next）。
  2. 下载安装 **Miniconda**：<https://docs.conda.io/en/latest/miniconda.html（装完后在开始菜单搜索并打开> **Anaconda Prompt**，后面所有命令都在 Anaconda Prompt 里输）。

---

## 四、第 1 步：下载代码并配好 Python 环境

在终端里逐行复制执行（**每输一行按一次回车，等它跑完再输下一行**）：

```bash
# 1. 下载代码仓库（如果网络慢，多试一次或开代理）
git clone https://github.com/YunXiaoyia/cotton_plane_reg.git

# 2. 进入代码文件夹
cd cotton_plane_reg

# 3. 创建名叫 plane_reg 的 Python 3.10 虚拟环境
conda create -n plane_reg python=3.10 -y

# 4. 激活进入这个环境（成功后命令行最前面会出现 (plane_reg)）
conda activate plane_reg
```

### 安装 PyTorch（按 `nvidia-smi` 看到的 CUDA 版本选一行即可）

- 如果 `nvidia-smi` 显示 **CUDA >= 12.4**（绝大多数新显卡/4090）：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```
- 如果显示 **CUDA 11.8 ~ 12.3**：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```

### 安装其余依赖（走清华国内镜像，下载很快）

```bash
pip install -r requirements_minimal.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 验证环境是否装对（无需数据，5 秒跑完）

```bash
python tests/test_v3_mh_irls.py
```

**看到最后一行打印 `ALL M1_v3_mh_irls_ctx UNIT TESTS PASSED!` 就说明环境 100% 配好了！**

---

## 五、第 2 步：一键解压并预处理 500 帧数据集

把师兄发给你的 **1.54 GB 压缩包**（例如 `天津大学&整数智能-棉包平面融合标注第一批数据交付文件-26.12.19.zip`）放到一个好找的位置（比如 `Downloads` 文件夹，**不用自己手动解压**！）。

在 `(plane_reg)` 环境下的 `cotton_plane_reg` 目录里运行下面**一条命令**（把引号里的路径换成你电脑上压缩包的真实路径）：

- **Linux 示例**：
  ```bash
  python scripts/prepare_from_vendor_zip.py --zip-path "/home/你的用户名/Downloads/天津大学&整数智能-棉包平面融合标注第一批数据交付文件-26.12.19.zip"
  ```
- **Windows 示例**：
  ```bash
  python scripts/prepare_from_vendor_zip.py --zip-path "D:\Downloads\天津大学&整数智能-棉包平面融合标注第一批数据交付文件-26.12.19.zip"
  ```
  > 小技巧：在 Windows 终端里，输完 `python scripts/prepare_from_vendor_zip.py --zip-path `（末尾留个空格）后，直接把压缩包文件用鼠标拖进黑框里，它会自动帮你填好完整路径，再按回车就行！

**等待约 30–60 秒**，脚本会自动完成：

1. 解压图片、掩码、点云、标定文件；
2. 自动修正外包标注整体偏靠前 2.1 cm 的问题，同时保留原始标注用于对比；
3. 自动把 500 帧按采集路段（episode）严格拆成 **339 帧训练集 / 60 帧验证集 / 101 帧测试集**；
4. 自动冒烟试读验证。

看到 **`全部准备完成！`** 就成功了。

---

## 六、第 3 步：一键启动模型训练

直接复制运行：

```bash
python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 4
```

- **显存如果只有 8 GB（如笔记本 4060）**：把 `--batch-size 4` 改成 `--batch-size 2`，再加 `--num-workers 0`（Windows 推荐加 `--num-workers 0` 防止多进程报错）：
  ```bash
  python scripts/train_v3_mh_irls.py --epochs 35 --batch-size 2 --num-workers 0
  ```
- **怎么看训练是否正常**：
  - 每隔几轮会打印一行类似：`[M1_v3_mh_irls_ctx Ep 15/35] ... val n=4.95(p50=2.12) z=8.4mm ... *BEST*`
  - 只要 `tr=`（训练损失）和 `val n=`（验证法向误差）整体在往下走、没有出现 `nan`，就说明训练完全正常。
  - 每次出现 `*BEST*` 都会自动把当前最好的权重存到 `checkpoints_v3_mh_irls/M1_v3_mh_irls_ctx_best.pt`。
- **耗时参考**：RTX 4090 上 35 轮约 **8–10 分钟**；3060/4060 上约 **20–30 分钟**。

---

## 七、第 4 步：在 101 帧测试集上跑考试（对比传统 RANSAC）

训练结束后运行：

```bash
python scripts/eval_v3_mh_irls.py
```

约 30 秒后会在屏幕打印对比表格：

- `M1_v3_mh_irls_ctx`：你刚训好的模型（综合融合输出）；
- `M1_v3_mh_irls_ctx (IRLS-only)`：模型内部的纯几何求解支路；
- `RANSAC-3D`：传统激光几何拟合基线。

你可以直接看 `n=`（平均法向误差，度）、`p50=`（中位误差）、`p95=`（最难 5% 误差）和 `z=`（深度误差，mm）。详细数值也会保存到 `results_v3_mh_irls/eval_v3_mh_irls.json`。

---

## 八、第 5 步：导出 ONNX 并生成可视化网页（用浏览器看图）

运行最后一条命令：

```bash
python scripts/export_and_vis_v3_mh_irls.py
```

（Linux 如需严格 FP32 校验，前面加 `NVIDIA_TF32_OVERRIDE=0 `）

约 1 分钟跑完后，你会得到两样东西：

1. **可部署的单文件 ONNX 权重**：在 `checkpoints_v3_mh_irls/` 下生成 `m1_v3_mh_irls_ctx_image_encoder.onnx` 和 `m1_v3_mh_irls_ctx_instance_head.onnx`，屏幕会打印数值误差和单帧推理毫秒数。
2. **离线可视化对比网页**：用浏览器（Chrome / Edge）直接双击打开：
   ```text
   results_v3_mh_irls/vis/index.html
   ```
   - 每张图**左边**是彩色照片叠加误差着色（绿 `<3°`、黄 `3–5°`、橙 `5–10°`、红 `>10°`），**右边**是俯视激光点云平面对比（绿线=标准答案，青线=你的模型，黄虚线=传统 RANSAC）。
   - 点开任意图片可以放大，按键盘左右方向键 `← / →` 连续翻帧查看。

---

## 九、常见报错急救表（遇到红字别慌，直接查这里）

| 报错关键词                                           | 原因                         | 解决办法                                                                              |
| :---------------------------------------------- | :------------------------- | :-------------------------------------------------------------------------------- |
| `CUDA out of memory`                            | 显卡显存不够                     | 把 `--batch-size 4` 改成 `--batch-size 2` 或 `--batch-size 1`                         |
| `No module named 'torch'` 或 `'cv2'`             | 没激活虚拟环境                    | 先运行 `conda activate plane_reg`，确认命令行开头有 `(plane_reg)`                             |
| `RuntimeError: DataLoader worker ...` (Windows) | Windows 多进程数据加载限制          | 命令末尾加上 `--num-workers 0`                                                          |
| `FileNotFoundError: 找不到压缩包`                     | 路径写错或没加引号                  | 路径里有 `&`、中文或空格时**必须用英文双引号 `""` 括起来**                                              |
| `torch.cuda.is_available() == False`            | 装成了 CPU 版 PyTorch          | 卸载重装带 `--index-url https://download.pytorch.org/whl/cu124` 的 PyTorch              |
| 第一次训练时下载 `resnet18` 卡住                          | 正在从 PyTorch 官网拉 45MB 预训练骨干 | 等 1 分钟，或找师兄把 `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth` 拷过去放到同路径即可离线跑 |
| `git clone` 连接超时                                | GitHub 国内直连不稳定             | 多试两次，或把压缩包版代码直接拷过去用（不一定要 `git clone`）                                             |
