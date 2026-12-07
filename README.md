<div align="center">
  <img src="assets/images/header.png" alt="DarkVGGT Logo" width="600"/>

  <h2>Seeing Through Darkness Using Thermal Geometry</h2>

  <picture><img src="assets/images/neurips2026.png" alt="NeurIPS 2026" width="342"/></picture>

  <p>
    <a href="https://arxiv.org/abs/2606.11326"><img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white' alt='arXiv'></a>
    <a href="https://darkvggt.github.io/"><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
  </p>

  <p>
    <a href="https://mnseong.github.io/">Minseong Kweon</a> &middot;
    <a href="https://wyzhao23.github.io/">Wenyuan Zhao</a> &middot;
    <a href="https://nuochen1203.github.io/">Nuo Chen</a> &middot;
    <a href="https://lulinliu.github.io/">Lulin Liu</a>
    <br>
    <a href="https://tracyhann.github.io/">Huiwen Han</a> &middot;
    <a href="https://scholar.google.com/citations?user=YfuA8zoAAAAJ&hl=en">Zihao Zhu</a> &middot;
    <a href="https://engineering.tamu.edu/electrical/profiles/sshakkottai.html">Srinivas Shakkottai</a> &middot;
    <a href="https://tiangroup.engr.tamu.edu/">Chao Tian</a> &middot;
    <a href="https://phai-lab.github.io/index.html">Zhiwen Fan</a>
  </p>
</div>

## Updates

- **[Dec 6, 2026]** DarkVGGT v1.1 and v1.1-calib weights, training and evaluation code released.
- **[Sep 24, 2026]** DarkVGGT is accepted to **NeurIPS 2026** 🎉
- **[Sep 7, 2026]** DarkVGGT v1.0 weights and inference code released.

## Overview

<p align="center">
  <img src="assets/gifs/overview.webp" alt="DarkVGGT overview" width="100%"/>
</p>

<p align="justify">
<strong>DarkVGGT</strong> is an RGB-Thermal feed-forward framework for robust 3D geometry estimation in low-visibility environments. Our model leverages complementary thermal pathways and selective thermal-to-RGB routing to recover reliable geometric cues under degraded RGB conditions. This improves dark-scene reconstruction while largely preserving VGGT’s well-lit performance.
</p>

## Pretrained Weights

All checkpoints load on top of [VGGT-1B](https://github.com/facebookresearch/vggt) and run in a single forward pass.

| Model | Input | Download Link | Description |
|---|---|---|---|
| **v1.0** | RGB + thermal | [checkpoint](https://huggingface.co/mskweon/darkvggt-v1.0) | Camera-ready model |
| **v1.1** | RGB + thermal | [checkpoint](https://huggingface.co/mskweon/darkvggt-v1.1) | Much better pose estimation |
| **v1.1-calib** | RGB + thermal + calibration | [checkpoint](https://huggingface.co/mskweon/darkvggt-v1.1) | Best depth when calibration is known |

### What's new in v1.1

- **Improved GSTR routing** and an **additional thermal-specific LoRA**.
- **Calibration-aware fusion** (v1.1-calib): a learnable module that aligns thermal features to the RGB view using the calibration.
- **Real RGB-thermal data only**: no synthetic thermal, with [OdomBeyondVision](https://arxiv.org/abs/2206.01589) Handheld added.

### Performance comparison

| Model | AbsRel ↓ | δ<1.25 ↑ | RMSE<sub>log</sub> ↓ | RRA@30 ↑ | RTA@30 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| VGGT-1B | 0.285 | 0.551 | 0.390 | 0.906 | 0.735 | 0.611 |
| DarkVGGT v1.0 | 0.140 | 0.825 | 0.246 | 0.987 | 0.883 | 0.720 |
| DarkVGGT v1.1 | 0.135 | 0.836 | 0.240 | **1.000** | **0.905** | 0.751 |
| DarkVGGT v1.1-calib | **0.130** | **0.843** | **0.235** | 0.988 | 0.902 | **0.754** |

Performance on the test sequences of ViViD++ and STheReO.

## Quick Start

### Installation

```bash
git clone git@github.com:phai-lab/DarkVGGT.git
cd DarkVGGT

conda create -n darkvggt python=3.10 -y
conda activate darkvggt

pip install -r requirements.txt
```

Download [VGGT-1B](https://github.com/facebookresearch/vggt) and the DarkVGGT checkpoints you need from [Pretrained Weights](#pretrained-weights) into a `checkpoints/` folder in the repository root:

```bash
hf download mskweon/darkvggt-v1.0 --include "*.pt" --include config.json --local-dir checkpoints   # v1.0
hf download mskweon/darkvggt-v1.1 --include "*.pt" --include config.json --local-dir checkpoints   # v1.1 and v1.1-calib
```

```
checkpoints/
├── vggt_1b.pt
├── darkvggt_v1.0.pt
├── darkvggt_v1.1.pt
└── darkvggt_v1.1_calib.pt
```

### Use DarkVGGT on sample sequence

We provide sample RGB-Thermal sequences for demo inference. The following command launches a [viser](https://github.com/viser-project/viser.git) viewer to visualize the point cloud and camera poses predicted by DarkVGGT:

```bash
python demo_viser.py --scene_dir ./samples                            # v1.0
python demo_viser.py --scene_dir ./samples --version v1.1
python demo_viser.py --scene_dir ./samples --version v1.1-calib
```

<p align="center">
  <img src="assets/gifs/viser_viewer.gif" alt="DarkVGGT viser viewer" width="800"/>
</p>

Our demo viewer enables direct comparison of reconstruction quality with the VGGT baseline.

### Use DarkVGGT on custom sequence

Lay out your own RGB-T sequence like `samples/`. The three calibration files are needed only for v1.1-calib:

```
scene_dir/
├── rgb/            000001.png, 000002.png, ...
├── thermal/        same file names as rgb/
├── cam_RGB.txt     3×3 RGB intrinsics, at the native RGB resolution        (v1.1-calib)
├── cam_T.txt       3×3 thermal intrinsics, at the native thermal resolution (v1.1-calib)
└── Tr_T2RGB.txt    4×4 thermal-to-RGB extrinsics, translation in metres   (v1.1-calib)
```

Then run the model directly:

```python
import torch
from inference import build_model, list_images, load_thermal_images, load_calibration
from darkvggt.utils.load_fn import load_and_preprocess_images

device = "cuda" if torch.cuda.is_available() else "cpu"
version = "v1.1-calib"  # "v1.0", "v1.1" or "v1.1-calib"
model = build_model("checkpoints/vggt_1b.pt", "checkpoints/darkvggt_v1.1_calib.pt", device, version=version)

scene_dir = "path/to/scene"
rgb_paths = list_images(f"{scene_dir}/rgb")
rgb = load_and_preprocess_images(rgb_paths).to(device)
thermal = load_thermal_images(f"{scene_dir}/thermal", rgb_paths).to(device)

calibration = {}
if version == "v1.1-calib":
    # intrinsics rescaled to the network input; Tr_T2RGB repeated per frame
    calibration = load_calibration(scene_dir, rgb_paths, rgb.shape[-2:], device)

with torch.no_grad():
    predictions = model(rgb, thermal, **calibration)

"""
Outputs:
    - predictions['depth']: predicted depth map
    - predictions['pose_enc']: predicted camera pose encoding
    - predictions['world_points']: 3D point cloud from the point head
"""
```

### Export COLMAP format

The following script converts a paired RGB-T sequence to COLMAP format:

```bash
python demo_colmap.py --scene_dir=/YOUR/SCENE_DIR/ --version v1.1-calib
```

Please ensure that images exist under `--scene_dir`'s `rgb` and `thermal` paths, and for v1.1-calib the three calibration files. The reconstruction result is saved under `--output_dir` (defaults to `/YOUR/SCENE_DIR/colmap`).

## Training and Evaluation

### Data preprocessing

Please refer to [`training/dataset_preparation/`](training/dataset_preparation/README.md) to sync with our setup.

### Training

```bash
cd training
torchrun --nproc_per_node=4 launch.py --config darkvggt_v1.1 --dataset vivid
```

- `--dataset`: `vivid`, `sthereo`, `dark3r`, `obv_handheld`
- `--config`: `darkvggt_v1.0`, `darkvggt_v1.1`, `darkvggt_v1.1_calib`

### Evaluation

```bash
python eval/evaluate.py --model v1.1 --checkpoint checkpoints/darkvggt_v1.1.pt --vggt-checkpoint checkpoints/vggt_1b.pt \
    --dataset vivid --output-dir results
```

## Acknowledgements

This codebase builds on the [VGGT](https://github.com/facebookresearch/vggt). We thank the authors for their great work!

## Citations

```bibtex
@inproceedings{kweon2026darkvggt,
  title={DarkVGGT: Seeing Through Darkness Using Thermal Geometry},
  author={Kweon, Minseong and Zhao, Wenyuan and Chen, Nuo and Liu, Lulin and Han, Huiwen and Zhu, Zihao and Shakkottai, Srinivas and Tian, Chao and Fan, Zhiwen},
  booktitle={NeurIPS},
  year={2026}
}
```
