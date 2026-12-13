"""Model Koreksi Motion Artifact (Modul 2) & Loss Function (L1 + SSIM).

Menyediakan 3 arsitektur Deep Learning untuk perbandingan sesuai PPT:
1. VanillaUNet       : Baseline U-Net standar (L1 loss)
2. ResAttentionUNet  : Rekomendasi utama (Residual blocks + Attention Gates + Global Residual, L1 + SSIM)
3. Pix2Pix           : Conditional GAN (UNet Generator + PatchGAN Discriminator)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Differentiable SSIM + L1 Loss (Pure PyTorch)
# ---------------------------------------------------------------------------
def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return window_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Mengembalikan 1 - SSIM untuk citra 1-channel [0, 1] (selalu dihitung dalam float32 agar stabil)."""
    pred_f = pred.float()
    target_f = target.float()
    window = _gaussian_window(window_size, 1.5, pred_f.device).type_as(pred_f)
    pad = window_size // 2

    mu1 = F.conv2d(pred_f, window, padding=pad)
    mu2 = F.conv2d(target_f, window, padding=pad)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(pred_f * pred_f, window, padding=pad) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(target_f * target_f, window, padding=pad) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(pred_f * target_f, window, padding=pad) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-6
    )
    return 1.0 - ssim_map.mean()


class L1SSIMLoss(nn.Module):
    """Kombinasi L1 Loss + SSIM Loss untuk menjaga ketajaman sekaligus struktur anatomi."""

    def __init__(self, alpha_l1: float = 0.7, alpha_ssim: float = 0.3) -> None:
        super().__init__()
        self.alpha_l1 = alpha_l1
        self.alpha_ssim = alpha_ssim

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        target_f = target.float()
        return self.alpha_l1 * F.l1_loss(pred_f, target_f) + self.alpha_ssim * ssim_loss(pred_f, target_f)


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class AttentionGate(nn.Module):
    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * alpha


# ---------------------------------------------------------------------------
# 1. Vanilla U-Net (Baseline DL)
# ---------------------------------------------------------------------------
class VanillaUNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.head(d1))


# ---------------------------------------------------------------------------
# 2. Residual Attention U-Net (Rekomendasi Utama — Global Residual Learning)
# ---------------------------------------------------------------------------
class ResAttentionUNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32) -> None:
        super().__init__()
        self.enc1 = ResConvBlock(in_ch, base)
        self.enc2 = ResConvBlock(base, base * 2)
        self.enc3 = ResConvBlock(base * 2, base * 4)
        self.enc4 = ResConvBlock(base * 4, base * 8)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResConvBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.att4 = AttentionGate(base * 8, base * 8, base * 4)
        self.dec4 = ResConvBlock(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(base * 4, base * 4, base * 2)
        self.dec3 = ResConvBlock(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(base * 2, base * 2, base)
        self.dec2 = ResConvBlock(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.att1 = AttentionGate(base, base, max(8, base // 2))
        self.dec1 = ResConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        u4 = self.up4(b)
        d4 = self.dec4(torch.cat([u4, self.att4(u4, e4)], dim=1))

        u3 = self.up3(d4)
        d3 = self.dec3(torch.cat([u3, self.att3(u3, e3)], dim=1))

        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, self.att2(u2, e2)], dim=1))

        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, self.att1(u1, e1)], dim=1))

        # Global residual learning: prediksi koreksi halus yang ditambahkan ke input
        residual = self.head(d1)
        return torch.clamp(x + residual, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. Conditional GAN — PatchGAN Discriminator (untuk Pix2Pix)
# ---------------------------------------------------------------------------
class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN Discriminator yang menerima pasangan (corrupted, clean/fake)."""

    def __init__(self, in_ch: int = 2, base: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, base * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x_in: torch.Tensor, y_img: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_in, y_img], dim=1))


def build_corrector(model_name: str, base: int = 32) -> nn.Module:
    name = model_name.lower()
    if name == "vanilla_unet":
        return VanillaUNet(in_ch=1, out_ch=1, base=base)
    if name in ("res_attention_unet", "pix2pix"):
        return ResAttentionUNet(in_ch=1, out_ch=1, base=base)
    raise ValueError(f"Model koreksi tidak dikenal: {model_name}")
