"""Model Klasifikasi Motion Artifact (Modul 1) + Ekstraktor Fitur IQA untuk Baseline ML."""

from __future__ import annotations

import numpy as np
import timm
import torch
import torch.nn as nn
from scipy.ndimage import laplace, sobel


def build_classifier(
    model_name: str = "efficientnet_b0",
    num_classes: int = 4,
    pretrained: bool = True,
) -> nn.Module:
    """Membuat backbone CNN dari timm (efficientnet_b0, resnet50, densenet121, dll.)."""
    return timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Mengambil layer konvolusi terakhir untuk visualisasi Grad-CAM."""
    name = model_name.lower()
    if "efficientnet" in name:
        return model.conv_head
    if "resnet" in name:
        return model.layer4[-1]
    if "densenet" in name:
        return model.features.norm5
    # Fallback: cari Conv2d terakhir
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise ValueError(f"Tidak ditemukan Conv2d pada model {model_name}")
    return last_conv


def extract_iqa_features(img: np.ndarray) -> np.ndarray:
    """Ekstraksi fitur kualitas citra (IQA) klasik untuk baseline XGBoost / Random Forest.

    Fitur:
    1. Laplacian variance & mean abs (ketajaman tepi / blur)
    2. Sobel / Tenengrad gradient energy & mean
    3. Shannon entropy histogram intensitas
    4. Rasio energi frekuensi tinggi & menengah di spektrum 2D FFT (ringing/ghosting)
    5. Statistik intensitas (mean, std, p90-p10)
    """
    arr = np.asarray(img, dtype=np.float32)

    lap = laplace(arr)
    lap_var = float(np.var(lap))
    lap_abs = float(np.mean(np.abs(lap)))

    gx = sobel(arr, axis=0)
    gy = sobel(arr, axis=1)
    grad_mag = np.hypot(gx, gy)
    tenengrad = float(np.mean(grad_mag ** 2))
    grad_mean = float(np.mean(grad_mag))
    grad_std = float(np.std(grad_mag))

    hist, _ = np.histogram(arr, bins=64, range=(0.0, 1.0), density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log2(hist + 1e-12)) / 64.0)

    # Spektrum frekuensi 2D FFT
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(arr)))
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = max(1.0, min(cy, cx))

    total_e = float(np.sum(fft_mag) + 1e-8)
    low_e = float(np.sum(fft_mag[radius < 0.15 * max_r])) / total_e
    mid_e = float(np.sum(fft_mag[(radius >= 0.15 * max_r) & (radius < 0.50 * max_r)])) / total_e
    high_e = float(np.sum(fft_mag[radius >= 0.50 * max_r])) / total_e

    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    iqr_v = float(np.percentile(arr, 90) - np.percentile(arr, 10))

    return np.array(
        [
            lap_var,
            lap_abs,
            tenengrad,
            grad_mean,
            grad_std,
            entropy,
            low_e,
            mid_e,
            high_e,
            mean_v,
            std_v,
            iqr_v,
        ],
        dtype=np.float32,
    )
