# LiDAR-Enhanced MVSplat

基于 [MVSplat](https://github.com/donydchen/mvsplat) 的前馈式 3D Gaussian Splatting（3DGS）重建，用稀疏 LiDAR 测距约束 nuScenes 驾驶场景中的高斯定位。每个样本取同一路相机的两个关键帧 `[t-1, t+1]`，重建并渲染中间帧 `t`。训练覆盖六路相机，每个窗口独立处理。

## Installation

需要 NVIDIA GPU、支持 CUDA 的 PyTorch 与 TorchVision，以及与 PyTorch CUDA 版本匹配、可用于编译扩展的 CUDA Toolkit。以下命令从仓库根目录执行。PyTorch 安装与预训练权重下载见 [MVSplat 官方说明](https://github.com/donydchen/mvsplat#installation)。

```bash
conda create -n lidar-mvsplat python=3.10 -y
conda activate lidar-mvsplat
# 先按上方说明安装适配本机 CUDA 的 PyTorch 和 TorchVision。
python -m pip install -r requirements.txt nuscenes-devkit
# 拉取 CUDA 光栅化扩展使用的 GLM 头文件（首次安装）。
git clone --depth 1 --branch 0.9.9.8 https://github.com/g-truc/glm.git \
  diff-gaussian-rasterization-modified-main/third_party/glm
python -m pip install --no-build-isolation ./diff-gaussian-rasterization-modified-main
```

正式消融使用单张 RTX 4090 D、PyTorch 2.5.1+cu118 和 CUDA 11.8。

## Data and Checkpoints

从 [nuScenes 下载页](https://www.nuscenes.org/download) 获取 mini 或完整 trainval 数据。从 [MVSplat 项目仓库](https://github.com/donydchen/mvsplat) 下载 RE10K 预训练权重，保存为 `checkpoints/re10k.ckpt`。

```text
datasets/
├── nuscenes/               # mini
│   ├── maps/
│   ├── samples/
│   └── v1.0-mini/
└── nuscenes_trainval/      # 完整 trainval
    ├── maps/
    ├── samples/
    └── v1.0-trainval/
checkpoints/
└── re10k.ckpt
```

`samples/` 需包含相机图像和关键帧 `LIDAR_TOP` 点云。目录不同可以用 `dataset.root` 覆盖。

| 版本 | 训练场景 | 离线评测场景（`mode=test`） |
| --- | --- | --- |
| `v1.0-mini` | `mini_train` | `mini_val` |
| `v1.0-trainval` | 官方 `train` | 官方 `val` |

## Quick Start

用 RE10K 权重在 mini 的前向相机上直接评测。模型以 RGB 为输入，LiDAR 仅作为深度评分的参考。

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=E000 mode=test \
  dataset.root=datasets/nuscenes dataset.version=v1.0-mini \
  dataset.camera_names=null dataset.camera_name=CAM_FRONT \
  checkpointing.load=checkpoints/re10k.ckpt \
  dataset.load_lidar_depth=true model.encoder.use_lidar_bias_test=false \
  '~loss.lpips' test.compute_scores=true test.compute_depth_scores=true \
  test.save_image=true wandb.mode=disabled wandb.name=R0_mini \
  test.output_path=outputs/eval hydra.run.dir=outputs/runs/R0_mini
```

结果位于 `outputs/eval/R0_mini/`，包含渲染图、汇总指标和逐窗口记录。

## Training

`E101` 是本文采用的融合方案，训练时开启 LiDAR 逆深度监督与硬替换。`E000` 是同预算的纯视觉微调基线。以下命令从同一 RE10K 权重微调，使用正式消融的 80,190 步预算。

```bash
GROUP=E101  # 改为 E000 可训练纯视觉基线
CUDA_VISIBLE_DEVICES=0 python -m src.main "+experiment=$GROUP" mode=train \
  dataset.root=datasets/nuscenes_trainval dataset.version=v1.0-trainval \
  checkpointing.load=checkpoints/re10k.ckpt checkpointing.resume=false \
  trainer.max_steps=80190 wandb.mode=disabled "wandb.name=$GROUP" \
  "hydra.run.dir=outputs/train/$GROUP"
```

训练使用全参数微调、批大小 2、Adam 和 OneCycleLR，峰值学习率为 `1e-4`。权重保存在 `outputs/train/<组名>/checkpoints/`，周期保存间隔为 2,000 步。评测时请指定实际保存的 checkpoint 文件。

从已有训练 checkpoint 恢复时，将 `checkpointing.load` 改为对应文件并设置 `checkpointing.resume=true`，同时保留原组的训练配置和总步数。可在命令末尾加 `--cfg job` 查看 Hydra 合成配置。正式实验使用单卡和 `num_workers=0`。

## Evaluation

评测融合方案时，用其训练权重打开推理硬替换。以下示例使用正式实验的本地权重路径。从新克隆的仓库运行时，将 `CKPT` 改为自己训练保存的文件。

```bash
CKPT=outputs/ablation_trainval/20261119_104001_UTC/training/E101/checkpoints/final.ckpt
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=E101 mode=test \
  dataset.root=datasets/nuscenes_trainval dataset.version=v1.0-trainval \
  "checkpointing.load=$CKPT" dataset.load_lidar_depth=true \
  model.encoder.use_lidar_bias_test=true \
  test.compute_scores=true test.compute_depth_scores=true test.save_image=false \
  wandb.mode=disabled wandb.name=E101_test1 \
  test.output_path=outputs/eval hydra.run.dir=outputs/runs/E101_test1
```

- **同权重对照**：将推理硬替换设为 `false`，并将运行名称和 Hydra 输出目录改为 `E101_test0`。保持 LiDAR 加载开启以计算深度指标。
- **纯视觉微调基线**：使用 `+experiment=E000` 和对应权重，关闭推理硬替换。
- **R0 直接推理**：沿用 Quick Start 的设置，把数据路径和版本改为上述完整 trainval 设置，去掉两项相机覆盖以恢复六路相机，并另设运行名称。

`scores_all_avg.json` 记录全图 PSNR、SSIM、LPIPS，以及在有效 LiDAR 像素上汇总的硬替换前上下文深度 AbsRel 和 RMSE。`scores_per_sample.json` 保存场景、相机、窗口标识和逐窗口指标。指标文件在评测完成后写入 `test.output_path/<运行名称>/`。完整报告集包含 34,314 个窗口。

## Method and Ablations

编码器用共享特征和多视图代价体预测逆深度。LiDAR 单帧点云投影到各自的上下文图像，利用 nuScenes 动态物体标注过滤测点，同一像素保留最近的轴向深度。训练时在截断和硬替换前用有效测点施加 Smooth L1 逆深度监督。启用硬替换时，在构建高斯之前用测量值覆盖有效像素的预测深度，再按亚像素射线将轴向深度换算为射线距离。开启推理硬替换需要上下文点云和动态标注。

[实验配置](config/experiment/) 提供 `E000` 至 `E111`。三位数字依次表示逆深度监督、静态区域上下文 RGB 重建监督、训练硬替换。每个训练权重可分别运行 `test0`（关闭推理硬替换）和 `test1`（开启）。`full_shared` 是保留的探索配置，默认在 mini 上启用上下文重建监督。

| 方案 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 上下文 AbsRel ↓ | 上下文 RMSE（m）↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0 直接推理 | 23.0245 | 0.6345 | 0.3370 | 0.8752 | 15.9464 |
| `E000_test0` | 24.9374 | 0.6884 | 0.2483 | 1.1619 | 14.4238 |
| `E101_test1` | 24.5654 | 0.6784 | 0.2627 | 0.1811 | 6.4072 |

完整验证集上，纯视觉微调基线取得这三组中最佳的图像指标，融合方案取得最低的替换前上下文深度误差。

## Citation

本项目基于 MVSplat。引用基础方法时请使用 [ECCV 2024 正式会议论文](https://doi.org/10.1007/978-3-031-72664-4_21)。

```bibtex
@inproceedings{chen2024mvsplat,
  author    = {Chen, Yuedong and Xu, Haofei and Zheng, Chuanxia and Zhuang, Bohan
               and Pollefeys, Marc and Geiger, Andreas and Cham, Tat-Jen and Cai, Jianfei},
  title     = {{MVSplat}: Efficient {3D} Gaussian Splatting from Sparse Multi-View Images},
  booktitle = {Computer Vision -- ECCV 2024},
  pages     = {370--386},
  year      = {2024},
  doi       = {10.1007/978-3-031-72664-4_21}
}
```

## 致谢

感谢刘梦娇参与本项目的消融实验。

## 版权声明

Copyright © 2026 张雪丽. All rights reserved.

未经著作权人书面许可，不得复制、修改、发布、再许可或用于商业及学术成果申报。
