# ❄️📸 Frozen CLIP Priors

> *Frozen CLIP Priors for Robust Self-Supervised Poisson Inverse Problems* 🔬✨

This repository contains the code for our **ECCV 2026 submission** on robust image reconstruction under **Poisson noise**.

A compact and physics-aware reconstruction framework for **photon-limited inverse imaging**! 🎯

It combines an **ADMM-inspired unrolled plug-and-play solver** with a **frozen CLIP RN50 prior**, adapting foundation-model features to Poisson demosaicing and deblurring with only a lightweight trainable decoder.

## 🎨 Core Innovation

**Frozen CLIP Priors** are the ⭐ **core** ⭐ of this work.

Instead of training a restoration prior from scratch, the method reuses dense multi-scale features from a frozen **CLIP RN50** image encoder and learns a compact decoder that acts as the reconstruction prior inside an unrolled ADMM/PnP solver.

🔬 **Technical approach:**

- 📡 Handles photon-limited inverse problems with signal-dependent **Poisson noise**
- 🧩 Supports **CFA demosaicing** and **spatial deblurring**
- 🧠 Uses frozen CLIP RN50 dense features as a robust representation backbone
- 🛠️ Learns only a lightweight decoder/task adapter for efficient reconstruction
- 🔁 Unrolls ADMM-style iterations with physics-aware data consistency
- 🌱 Enables self-supervised learning with **GR2R** + **Equivariant Imaging**

## 🚀 Quick Start

### 🏃‍♀️ Train self-supervised demosaicing

```bash
python train.py --task demosaicing --loss gr2r --reg equivariant --alpha 0.1 --noise_sigma 0.01 --epochs 2000
```

### 🔬 Train supervised demosaicing

```bash
python train.py --task demosaicing --loss sup --reg none --alpha 0.0 --noise_sigma 0.01 --epochs 2000
```

### 🌫️ Train self-supervised deblurring

```bash
python train.py --task deblurring --loss gr2r --reg equivariant --alpha 0.1 --noise_sigma 0.01 --epochs 2000
```

### 📊 Evaluate a trained model

```bash
python test.py --task demosaicing --dataset bsds500 --loss gr2r --reg equivariant --noise_sigma 0.01 --save_mats
```

### 🖼️ Generate qualitative figures

```bash
python visual.py --task demosaicing --dataset BSDS500 --noise 0.01 --methods DPIR CLIP GSPnP RAM Ours Ours_sup --indices 13 19 2 --out results/demosaicing/pngs/demosaicing_sigma_0.01_comparison.png
```

## 🛠️ Available Experiments

| Script         | Description                                                               |
| -------------- | ------------------------------------------------------------------------- |
| `train.py`   | 🌟**Primary method** - Train the proposed unrolled CLIP-prior model |
| `test.py`    | Evaluate trained checkpoints on BSDS500 or DIV2K                          |
| `sota.py`    | Compare against DPIR, Transfer CLIP, GSPnP, RAM, and supervised baselines |
| `results.py` | Aggregate `.mat` files into PSNR/SSIM CSV summaries                     |
| `visual.py`  | Build qualitative comparison grids from saved `.mat` files              |

## 🏗️ Technical Architecture

- ❄️ **Frozen CLIP RN50 encoder**: dense multi-scale visual features kept fixed during training
- 🧠 **Lightweight decoder**: trainable prior module adapted to reconstruction
- 🔁 **Unrolled ADMM/PnP solver**: alternates data consistency and prior updates
- 📐 **Physics operators**: CFA demosaicing and convolutional deblurring
- 🌱 **Self-supervised training**: GR2R measurement-domain re-corruption + Equivariant Imaging
- 📊 **Metrics**: PSNR and SSIM on BSDS500 and DIV2K

## 📁 Repository Structure

```text
.
|-- train.py              # Train the proposed unrolled model
|-- test.py               # Evaluate trained checkpoints on BSDS500 or DIV2K
|-- sota.py               # Evaluate baseline methods and SOTA comparisons
|-- results.py            # Aggregate .mat results into CSV summaries
|-- visual.py             # Build qualitative comparison figures from .mat files
|-- config.json           # Solver parameters for the proposed method
|-- config_sota.json      # Solver parameters for baselines
|-- libs/                 # CLIP denoising modules and custom losses
|-- deepinv/              # Local DeepInverse snapshot used by the experiments
|-- trained_models/       # Local checkpoint directory, not tracked by git
|-- bsds500_data/         # BSDS500 data directory
|-- div2k_data/           # DIV2K data directory
`-- results/              # Evaluation outputs, CSV files, figures, and .mat files
```

## ⚙️ Setup

Create an environment with PyTorch and install the local package in editable mode:

```bash
pip install -e .
pip install opencv-python
pip install git+https://github.com/openai/CLIP.git
```

The scripts also use `torch`, `torchvision`, `numpy`, `scipy`, `matplotlib`, `pillow`, `h5py`, and `tqdm`, which are declared in `setup.py`.

CUDA is recommended for training and evaluation. Some baselines in `sota.py` may download pretrained models through `deepinv` the first time they are used.

## 🗂️ Data

The training script uses **BSDS500** and downloads it automatically through the local `deepinv` dataset loader:

```text
bsds500_data/
`-- BSDS500-master/
```

**DIV2K** is expected to be available locally because the evaluation scripts instantiate it with `download=False`:

```text
div2k_data/
|-- DIV2K_valid_HR/
`-- DIV2K_valid_HR.zip
```

The paper evaluates BSDS500 and DIV2K with 256 x 256 images, using resizing or center cropping depending on the script and dataset.

## 💾 Checkpoints

The CLIP denoiser initialization is expected at:

```text
trained_models/net_g_latest.pth
```

Trained reconstruction checkpoints are saved under `trained_models/`. The current training script writes names of the form:

```text
trained_models/recons_<task>_loss_<loss>_model_clip_denoiser_sigma_<sigma>_reg_<reg>.pth
```

The test script also searches legacy names and the `trained_models/final_ckpts/` folder.

## 🎛️ Training Options

| Option            | Values                                                         |
| ----------------- | -------------------------------------------------------------- |
| `--task`        | `demosaicing`, `deblurring`                                |
| `--loss`        | `gr2r`, `self`, `sup`                                    |
| `--reg`         | `equivariant`, `none`, `profe`, `classifier`, `clip` |
| `--noise_sigma` | `0.01`, `0.05`                                             |
| `--img_size`    | default:`256`                                                |
| `--patch_size`  | default:`128`                                                |
| `--batch_size`  | default:`32`                                                 |
| `--algo_config` | default:`config.json`                                        |
| `--clip_ckpt`   | default:`trained_models/net_g_latest.pth`                    |

Outputs are written to:

```text
results/<task>/pngs/
results/<task>/csvs/
results/<task>/mats/
trained_models/
```

## 🧪 Evaluation

### BSDS500

```bash
python test.py --task demosaicing --dataset bsds500 --loss gr2r --reg equivariant --noise_sigma 0.01 --save_mats
```

### DIV2K

```bash
python test.py --task demosaicing --dataset div2k --loss gr2r --reg equivariant --noise_sigma 0.01 --save_mats
```

### Deblurring

```bash
python test.py --task deblurring --dataset bsds500 --loss gr2r --reg equivariant --noise_sigma 0.01 --save_mats
```

### Specific checkpoint

```bash
python test.py --task deblurring --dataset div2k --loss sup --reg none --noise_sigma 0.05 --ckpt_path trained_models/final_ckpts/recons_deblurring_loss_sup_model_clip_denoiser_sigma_0.05_reg_none.pth
```

## 🧭 Baseline Evaluation

`sota.py` evaluates baselines such as **DPIR**, **Transfer CLIP**, **GSPnP**, **RAM**, and the supervised model.

The script currently uses constants at the top of the file:

```python
TASK = "demosaicing"
DATASET = "DIV2K"
NOISE_SIGMA = 0.01
METHODS_TO_TEST = ["DPIR"]
```

Edit those values, then run:

```bash
python sota.py --config config_sota.json
```

The SOTA configuration file stores ADMM/PnP hyperparameters per task, method, and noise level.

## 📈 Results Aggregation

After saving `.mat` files for several methods, aggregate the per-image PSNR and SSIM values:

```bash
python results.py
```

This writes CSV summaries under:

```text
results/demosaicing/csvs/
results/deblurring/csvs/
```

## 🖼️ Qualitative Figures

Generate a comparison grid from saved `.mat` files:

```bash
python visual.py --task demosaicing --dataset BSDS500 --noise 0.01 --methods DPIR CLIP GSPnP RAM Ours Ours_sup --indices 13 19 2 --out results/demosaicing/pngs/demosaicing_sigma_0.01_comparison.png
```

For deblurring:

```bash
python visual.py --task deblurring --dataset BSDS500 --noise 0.01 --methods DPIR CLIP GSPnP RAM Ours Ours_sup --rows 3
```

The script reads from:

```text
results/<task>/mats/<dataset>/sigma_<noise>/<method>/img_*.mat
```

## 📊 Representative Paper Results

The ECCV submission reports that the self-supervised model approaches the supervised variant while improving robustness under dataset shift.

| Task        | Noise | Dataset | Ours (Self) PSNR / SSIM | Ours (Sup) PSNR / SSIM |
| ----------- | ----- | ------- | ----------------------- | ---------------------- |
| Demosaicing | 0.01  | BSDS500 | 30.53 / 0.8609          | 30.75 / 0.8703         |
| Demosaicing | 0.01  | DIV2K   | 30.30 / 0.8641          | 30.56 / 0.8735         |
| Demosaicing | 0.05  | BSDS500 | 26.78 / 0.7314          | 27.04 / 0.7522         |
| Demosaicing | 0.05  | DIV2K   | 26.60 / 0.7435          | 26.91 / 0.7669         |
| Deblurring  | 0.01  | BSDS500 | 29.51 / 0.8257          | 29.80 / 0.8380         |
| Deblurring  | 0.01  | DIV2K   | 28.97 / 0.8238          | 29.27 / 0.8362         |
| Deblurring  | 0.05  | BSDS500 | 27.45 / 0.7532          | 27.58 / 0.7613         |
| Deblurring  | 0.05  | DIV2K   | 27.00 / 0.7564          | 27.18 / 0.7666         |

## ⚡ Performance Benefits

- 🎯 **Robustness**: stronger transfer under BSDS500-to-DIV2K dataset shift
- 🌱 **Self-supervision**: competitive reconstructions without clean ground truth
- ❄️ **Frozen foundation prior**: CLIP features provide stable content-related representations
- 🚀 **Efficiency**: 10.99M trainable parameters, 0.09 TFLOPs, and 0.0242 s in the paper benchmark
- 🔧 **Modularity**: same framework supports Poisson demosaicing and deblurring

## ⭐ Citation

If you find this project useful in your research, please consider citing the paper.

```bibtex
@inproceedings{anonymous2026frozenclip,
  title={Frozen CLIP Priors for Robust Self-Supervised Poisson Inverse Problems},
  author={Anonymous},
  booktitle={European Conference on Computer Vision},
  year={2026}
}
```

*Bringing frozen foundation priors to photon-limited inverse imaging* 💖
----------------------------------------------------------------------

*🌸 Keep learning, keep reconstructing! 🌸*
