# Binary Classification of AI-Generated vs. Real Images: A Dual-Stream Hybrid Feature Extraction Approach

Official code repository for the **IEEE ICISS 2026** (Scopus-indexed) paper:

> **Binary Classification of AI-Generated vs. Real Images: A Dual-Stream Hybrid Feature Extraction Approach using MobileNetV2 and EfficientNet-B0**  
> **First Author:** Jovan Edric Sumarto (BINUS University)  
> **DOI:** [10.1109/ICISS71466.2026.11715246](https://doi.org/10.1109/ICISS71466.2026.11715246)

## Overview

End-to-end fine-tuning of large deep learning architectures for AI-generated image detection can be computationally expensive. This work proposes a lightweight, frozen **Dual-Stream Hybrid Feature Extraction** pipeline that combines complementary visual representations from two pre-trained CNN backbones—**MobileNetV2** and **EfficientNet-B0**—and classifies the fused features with a **Linear Support Vector Machine (LinearSVC)**.

### Pipeline Architecture

1. **Input Preprocessing:** Images resized to `96 x 96 x 3` (batched at `256`) and routed through backbone-specific preprocessing (`mobilenet_v2.preprocess_input` and `efficientnet.preprocess_input`).
2. **Dual-Stream Frozen Backbones:**
   - **Stream 1:** ImageNet pre-trained `MobileNetV2` (`include_top=False`, Global Average Pooling) -> **1,280-dim** vector.
   - **Stream 2:** ImageNet pre-trained `EfficientNet-B0` (`include_top=False`, Global Average Pooling) -> **1,280-dim** vector.
3. **Feature Fusion:** Horizontal concatenation (`np.hstack`) producing a **2,560-dim** hybrid representation.
4. **Classification:** `StandardScaler` normalization followed by `LinearSVC(max_iter=5000, dual=False, random_state=42)`.

## Experimental Results

Evaluated on **100,000 training images** and **20,000 balanced test images** (10,000 `FAKE` / 10,000 `REAL`):

| Method | Feature Dim | Test Accuracy | Macro F1 | SVM Train Time |
| :--- | :---: | :---: | :---: | :---: |
| MobileNetV2 + LinearSVC (Baseline) | 1,280 | ~89% | 0.89 | 42.59 s |
| Best Single-Model Baseline (Paper) | 1,280 | 89.40% | — | 34.70 s (EffNet-B0) |
| **Proposed Dual-Stream Hybrid + LinearSVC** | **2,560** | **92.89%** (**+3.49 pp**) | **0.93** | **73.59 s** |

- Dual-stream feature extraction runtime on Colab GPU: **3.34 min** (100k train) and **0.65 min** (20k test).
- Balanced test performance on both classes (`FAKE`: 0.93 precision / 0.93 recall / 0.93 F1; `REAL`: 0.93 precision / 0.93 recall / 0.93 F1).

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_proposed_dual_stream_hybrid.ipynb   # Proposed Dual-Stream (MobileNetV2 + EfficientNet-B0 + LinearSVC)
│   ├── 02_baseline_mobilenetv2.ipynb          # Single-stream MobileNetV2 baseline
│   └── 03_baseline_efficientnetb0.ipynb       # Single-stream EfficientNet-B0 baseline
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset Setup

The dataset is not included in this repository due to file size limits. Organize your binary classification dataset (100,000 train / 20,000 test images, e.g., CIFAKE) as follows:

```text
data/
├── train/
│   ├── FAKE/
│   └── REAL/
└── test/
    ├── FAKE/
    └── REAL/
```

## Quickstart

### Local Environment

```bash
git clone https://github.com/<your-username>/ai-vs-real-dual-stream-ieee-iciss2026.git
cd ai-vs-real-dual-stream-ieee-iciss2026
pip install -r requirements.txt
jupyter notebook notebooks/01_proposed_dual_stream_hybrid.ipynb
```

### Google Colab

1. Upload any notebook from `notebooks/` to Google Colab.
2. Set `USE_COLAB_DRIVE = True` in Cell 1 and point `DRIVE_ZIP_PATH` to your dataset archive in Google Drive.
3. Click **Runtime -> Run all**.

## Citation

If you find this work helpful, please cite our IEEE ICISS 2026 paper:

```bibtex
@inproceedings{sumarto2026binary,
  author    = {Sumarto, Jovan Edric},
  title     = {Binary Classification of AI-Generated vs. Real Images: A Dual-Stream Hybrid Feature Extraction Approach using MobileNetV2 and EfficientNet-B0},
  booktitle = {2026 International Conference on ICT for Smart Society (ICISS)},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICISS71466.2026.11715246}
}
```
