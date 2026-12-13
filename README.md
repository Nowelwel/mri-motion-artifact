# MRI Motion Artifact Detection & Correction

Two-stage deep learning pipeline and desktop workstation for automated motion artifact severity grading and retrospective image restoration on brain T1-weighted MRI (MR-ART dataset).

## Overview

The system operates sequentially across two modules:

1. **Detection & Grading (4-Class Classification):** Classifies 2D axial MRI slices into `clean`, `mild`, `moderate`, or `severe` motion artifact levels (`XGBoost` baseline vs `EfficientNet-B0`, `ResNet-50`, `DenseNet-121`).
2. **Routing Policy:**
   - `clean` -> Passed directly without modification.
   - `mild` / `moderate` -> Routed to Module 2 for artifact correction.
   - `severe` -> Flagged for re-acquisition (*re-scan*) to mitigate structural hallucination.
3. **Artifact Correction (Image-to-Image Restoration):** Restores `mild` and `moderate` slices (`Non-Local Means` baseline vs `Vanilla U-Net`, `ResAttention U-Net` with L1 + SSIM loss, and `Pix2Pix` cGAN).

## Project Structure

```text
mri-motion-artifact/
├── app/
│   └── desktop_app.py           # Tkinter desktop workstation (Analysis & MR-ART Viewer)
├── configs/
│   └── config.yaml              # Paths, patient-level split, k-space params, hyperparameters
├── scripts/
│   ├── run_app.bat              # Launch desktop application
│   ├── download_dataset.bat     # Download MR-ART dataset (auto-resume)
│   └── train_all.bat            # End-to-end preprocessing, training, and evaluation
├── src/
│   ├── data/
│   │   ├── download_mrart.py    # OpenNeuro ds004173 downloader
│   │   ├── kspace_motion.py     # 2D FFT k-space motion artifact simulator
│   │   ├── prepare_slices.py    # Axial slicing, patient-level split, synthetic generation
│   │   └── datasets.py          # PyTorch Dataset definitions
│   ├── models/
│   │   ├── classifiers.py       # timm CNN backbones & IQA feature extractor
│   │   └── correctors.py        # VanillaUNet, ResAttentionUNet, PatchGAN, L1+SSIM loss
│   ├── train/
│   │   ├── train_detection.py   # Module 1 training & benchmark
│   │   └── train_correction.py  # Module 2 training & benchmark
│   ├── eval/
│   │   └── evaluate_pipeline.py # End-to-end eval, Grad-CAM, real MR-ART, repeat-scan rate
│   └── utils/
│       └── config.py            # Relative-path configuration loader
├── data/                        # Raw and processed data (gitignored)
├── models/                      # Trained checkpoints .pt (gitignored -> GitHub Releases)
├── results/                     # Metrics, confusion matrices, visual comparisons (gitignored)
└── requirements.txt
```

## Installation

```bash
git clone <repository-url>
cd mri-motion-artifact

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate         # Linux / macOS

# Install PyTorch with CUDA matching your GPU driver (e.g., cu130 / cu128)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## Usage

### 1. Inference Only (Pre-trained Weights)

Download `classifier_best.pt` and `corrector_best.pt` from **GitHub Releases** and place them in `models/`, then launch the desktop application:

```bash
python app/desktop_app.py
```

On Windows, `scripts\run_app.bat` launches the same application directly using `.venv`.

### 2. Full Training Pipeline (From Scratch)

#### Dataset Acquisition (OpenNeuro MR-ART `ds004173`)

```bash
# Full dataset (148 subjects, auto-resume enabled)
python src/data/download_mrart.py

# Optional subset for quick validation
python src/data/download_mrart.py --max-subjects 30
```

#### Preprocessing & k-space Simulation

```bash
python src/data/prepare_slices.py
```

Generates patient-level splits (`70/15/15`), real MR-ART slices (`data/processed/`), and 4-class synthetic paired slices (`data/synthetic/`).

#### Model Training & Evaluation

```bash
# Module 1 — 4-Class Detection
python src/train/train_detection.py --epochs 20 --batch-size 16

# Module 2 — Artifact Correction (mild & moderate)
python src/train/train_correction.py --epochs 20 --batch-size 8

# Resume Module 2 from last epoch checkpoint
python src/train/train_correction.py --epochs 20 --resume

# Run specific models only
python src/train/train_detection.py --models xgboost efficientnet_b0 resnet50 densenet121 --epochs 20
python src/train/train_correction.py --models nlm vanilla_unet res_attention_unet pix2pix --epochs 20

# End-to-End Evaluation (Repeat-Scan Reduction, Grad-CAM, Real MR-ART)
python src/eval/evaluate_pipeline.py
```

Default hyperparameters (`epochs`, `batch_size`, `lr`, `models`) are configurable in [configs/config.yaml](configs/config.yaml). All best checkpoints are exported to `models/` and benchmark reports to `results/`.

## References

- Nárai, Á., et al. (2022). *Movement-related artefacts (MR-ART) dataset of matched motion-corrupted and clean structural MRI brain scans*. Scientific Data, 9(1), 630.
- Küstner, T., et al. (2019). *Retrospective correction of motion-affected MR images using deep learning frameworks*. Magnetic Resonance in Medicine, 82(4), 1527–1540.
- Duffy, B. A., et al. (2021). *Retrospective motion artifact correction of structural MRI images using deep learning improves the quality of cortical surface reconstructions*. NeuroImage, 230, 117756.
