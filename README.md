# LiDAR-Enhanced MVSplat

This project builds on [MVSplat](https://github.com/donydchen/mvsplat) for feed-forward 3D Gaussian Splatting (3DGS), using sparse LiDAR measurements to constrain Gaussian placement in nuScenes driving scenes. Each window uses two keyframes from the same camera, `[t-1, t+1]`, to reconstruct and render the intermediate frame `t`. Training covers all six camera views and processes each window independently.

## Quick Start

### 1. Set up the environment

You need an NVIDIA GPU, CUDA-enabled PyTorch and TorchVision, and a CUDA Toolkit that matches your PyTorch build for compiling the CUDA extension. Run the commands below from the repository root. See the [official MVSplat instructions](https://github.com/donydchen/mvsplat#installation) for PyTorch setup and pretrained checkpoints.

```bash
conda create -n lidar-mvsplat python=3.10 -y
conda activate lidar-mvsplat
python -m pip install -r requirements.txt nuscenes-devkit
git clone --depth 1 --branch 0.9.9.8 https://github.com/g-truc/glm.git \
  diff-gaussian-rasterization-modified-main/third_party/glm
python -m pip install --no-build-isolation ./diff-gaussian-rasterization-modified-main
```


### 2. Download the dataset and checkpoint

Download the mini or full trainval split from [nuScenes](https://www.nuscenes.org/download). Download the pretrained RE10K checkpoint from the [MVSplat repository](https://github.com/donydchen/mvsplat) and save it as `checkpoints/re10k.ckpt`.

```text
datasets/
├── nuscenes/               # mini
│   ├── maps/
│   ├── samples/
│   └── v1.0-mini/
└── nuscenes_trainval/      # full trainval
    ├── maps/
    ├── samples/
    └── v1.0-trainval/
checkpoints/
└── re10k.ckpt
```

`samples/` must contain the camera images and keyframe `LIDAR_TOP` scans. Set `dataset.root` if your data is stored elsewhere.

| Version | Training scenes | Offline evaluation scenes (`mode=test`) |
| --- | --- | --- |
| `v1.0-mini` | `mini_train` | `mini_val` |
| `v1.0-trainval` | Official `train` | Official `val` |

### 3. Run inference on nuScenes mini

Evaluate the pretrained RE10K checkpoint on the front camera of nuScenes mini. The model receives RGB inputs, and LiDAR serves as the depth reference for scoring.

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

Rendered images, aggregate metrics, and per-window records are saved to `outputs/eval/R0_mini/`.

## Training

`E101` enables LiDAR inverse-depth supervision and hard depth replacement during training. `E000` is the RGB-only fine-tuning baseline. Both start from the same RE10K checkpoint and use the reported budget of 80,190 training steps.

```bash
GROUP=E101  # Use E000 to train the RGB-only baseline.
CUDA_VISIBLE_DEVICES=0 python -m src.main "+experiment=$GROUP" mode=train \
  dataset.root=datasets/nuscenes_trainval dataset.version=v1.0-trainval \
  checkpointing.load=checkpoints/re10k.ckpt checkpointing.resume=false \
  trainer.max_steps=80190 wandb.mode=disabled "wandb.name=$GROUP" \
  "hydra.run.dir=outputs/train/$GROUP"
```

Training fine-tunes all parameters with a batch size of 2, Adam, and OneCycleLR at a peak learning rate of `1e-4`. Checkpoints are saved every 2,000 steps under `outputs/train/<group>/checkpoints/`. Pass the path of the saved checkpoint you want to evaluate.

To resume training, point `checkpointing.load` to the saved training checkpoint and set `checkpointing.resume=true`. Keep the original experiment configuration and total step count. Append `--cfg job` to inspect the resolved Hydra configuration. The reported experiments used one GPU and `num_workers=0`.

## Evaluation

To evaluate the fusion model, load its trained checkpoint and enable hard replacement at inference. The example uses the local checkpoint path from the reported experiment. In a fresh clone, set `CKPT` to a checkpoint saved by your training run.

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

- **Same-checkpoint comparison.** Set inference hard replacement to `false` and use `E101_test0` for the run name and Hydra output directory. Keep LiDAR loading enabled to compute the depth metrics.
- **RGB-only fine-tuning baseline.** Use `+experiment=E000` with its trained checkpoint and disable inference hard replacement.
- **R0 direct inference.** Start from the Quick Start command, switch the data root and version to full trainval, remove both camera overrides to evaluate all six cameras, and use a separate run name.

`scores_all_avg.json` records full-image PSNR, SSIM, and LPIPS, along with context-depth AbsRel and RMSE before hard replacement, aggregated over valid LiDAR pixels. `scores_per_sample.json` stores scene, camera, and window identifiers and per-window metrics. Both files are written to `test.output_path/<run-name>/` when evaluation completes. The full validation set contains 34,314 windows.

## Method and Ablations

The encoder predicts inverse depth from shared image features and a multi-view cost volume. A single LiDAR scan is projected into each context image, with nuScenes dynamic object annotations used to filter points. If multiple points project to the same pixel, the nearest axial depth is retained. During training, valid measurements provide Smooth L1 supervision on inverse depth before clamping and hard replacement. When hard replacement is enabled, measured depths replace predictions at valid pixels before Gaussian construction. Axial depth is then converted to distance along the subpixel camera ray. Inference with hard replacement requires context LiDAR scans and dynamic object annotations.

The [experiment configurations](config/experiment/) range from `E000` to `E111`. The three digits indicate inverse-depth supervision, context RGB reconstruction supervision in static regions, and training-time hard replacement, respectively. Each checkpoint can be evaluated with inference hard replacement disabled (`test0`) or enabled (`test1`). The exploratory `full_shared` configuration defaults to mini with context reconstruction supervision enabled.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Context AbsRel ↓ | Context RMSE (m)↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0 direct inference | 23.0245 | 0.6345 | 0.3370 | 0.8752 | 15.9464 |
| `E000_test0` | 24.9374 | 0.6884 | 0.2483 | 1.1619 | 14.4238 |
| `E101_test1` | 24.5654 | 0.6784 | 0.2627 | 0.1811 | 6.4072 |

On the full validation set, the RGB-only fine-tuned baseline has the best image metrics among these three settings. The fusion model has the lowest context-depth errors before hard replacement.

## Citation

This project builds on MVSplat. Cite the [ECCV 2024 conference paper](https://doi.org/10.1007/978-3-031-72664-4_21) when referencing the original method.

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

## Acknowledgments

We thank Mengjiao Liu for contributing to the ablation experiments.

## Copyright

Copyright © 2026 Xueli Zhang. All rights reserved.

Copying, modification, distribution, sublicensing, and use in commercial activities or academic submissions require prior written permission from the copyright holder.
