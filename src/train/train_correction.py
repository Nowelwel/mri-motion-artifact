"""Training & Perbandingan Modul 2 — Koreksi Motion Artifact (Kelas Mild & Moderate).

Model yang dibandingkan:
- Baseline Klasik : nlm (Non-Local Means Denoising)
- Deep Learning   : vanilla_unet (L1), res_attention_unet (L1 + SSIM), pix2pix (Conditional GAN)

Output:
- models/cor_<model>.pt
- models/corrector_best.pt                    (otomatis dipilih berdasarkan Val SSIM terbaik)
- results/correction/correction_comparison.csv
- results/correction/visual_<model>.png       (perbandingan Input vs Koreksi vs Target + Error Map)

Penggunaan:
    python src/train/train_correction.py
    python src/train/train_correction.py --models nlm vanilla_unet res_attention_unet --epochs 25
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_nl_means, estimate_sigma
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets import SyntheticCorrectionDataset
from src.models.correctors import (
    L1SSIMLoss,
    PatchGANDiscriminator,
    build_corrector,
)
from src.utils.config import load_config, resolve_path


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_image_metrics(
    pred_np: np.ndarray, target_np: np.ndarray
) -> Tuple[float, float, float]:
    psnr = float(peak_signal_noise_ratio(target_np, pred_np, data_range=1.0))
    ssim = float(structural_similarity(target_np, pred_np, data_range=1.0))
    mae = float(np.mean(np.abs(target_np - pred_np)))
    return psnr, ssim, mae


def save_visual_grid(
    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    model_name: str,
    out_path: Path,
) -> None:
    """Menyimpan grid 4 kolom: Input | Koreksi | Ground Truth | Error Map (5x)."""
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 4, figsize=(12, 3.0 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    titles = ["Input (Artifact)", f"Koreksi ({model_name})", "Ground Truth (Clean)", "Error Map (5x)"]
    for r, (x_img, p_img, y_img) in enumerate(samples):
        err = np.clip(np.abs(y_img - p_img) * 5.0, 0.0, 1.0)
        for c, im in enumerate([x_img, p_img, y_img, err]):
            axes[r, c].imshow(im, cmap="gray" if c < 3 else "hot", vmin=0.0, vmax=1.0)
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10)
            axes[r, c].axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Baseline Klasik: Non-Local Means
# ---------------------------------------------------------------------------
def evaluate_nlm_baseline(
    test_ds: SyntheticCorrectionDataset, results_dir: Path, max_samples: int = 300
) -> Dict[str, object]:
    print("\n================ [Modul 2] Baseline Klasik: Non-Local Means ================")
    n_eval = min(len(test_ds), max_samples)
    indices = np.linspace(0, len(test_ds) - 1, num=n_eval, dtype=int)

    psnrs, ssims, maes = [], [], []
    vis_samples = []

    for i, idx in enumerate(tqdm(indices, desc="Eval NLM", leave=False)):
        x_t, y_t = test_ds[int(idx)]
        x_np = x_t.squeeze(0).numpy()
        y_np = y_t.squeeze(0).numpy()
        sigma_est = float(np.mean(estimate_sigma(x_np)))
        pred = np.clip(
            denoise_nl_means(
                x_np, h=max(0.02, 0.85 * sigma_est), fast_mode=True, patch_size=5, patch_distance=6
            ),
            0.0,
            1.0,
        ).astype(np.float32)

        p, s, m = compute_image_metrics(pred, y_np)
        psnrs.append(p)
        ssims.append(s)
        maes.append(m)
        if i < 4:
            vis_samples.append((x_np, pred, y_np))

    save_visual_grid(vis_samples, "nlm", results_dir / "visual_nlm.png")
    row = {
        "model": "nlm",
        "type": "classical_baseline",
        "val_ssim": float("nan"),
        "test_psnr": float(np.mean(psnrs)),
        "test_ssim": float(np.mean(ssims)),
        "test_mae": float(np.mean(maes)),
    }
    print(f"[NLM] Test PSNR={row['test_psnr']:.2f} dB | SSIM={row['test_ssim']:.4f} | MAE={row['test_mae']:.4f}")
    return row


# ---------------------------------------------------------------------------
# 2. Deep Learning Correctors (Vanilla U-Net, ResAttention U-Net, Pix2Pix)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_corrector_dl(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    collect_visuals: int = 0,
) -> Tuple[float, float, float, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    model.eval()
    psnrs, ssims, maes = [], [], []
    vis: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        pred = model(x).clamp(0.0, 1.0).cpu().numpy()
        x_np = x.cpu().numpy()
        y_np = y.numpy()

        for b in range(pred.shape[0]):
            p_im = pred[b, 0]
            y_im = y_np[b, 0]
            p, s, m = compute_image_metrics(p_im, y_im)
            psnrs.append(p)
            ssims.append(s)
            maes.append(m)
            if len(vis) < collect_visuals:
                vis.append((x_np[b, 0], p_im, y_im))

    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(maes)), vis


def train_unet_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    use_amp: bool,
    device: torch.device,
    models_dir: Path,
    results_dir: Path,
    resume: bool = False,
) -> Tuple[Dict[str, object], Path]:
    print(f"\n================ [Modul 2] Deep Learning: {model_name} ================")
    model = build_corrector(model_name, base=32).to(device)
    criterion = nn.L1Loss() if model_name == "vanilla_unet" else L1SSIMLoss(alpha_l1=0.7, alpha_ssim=0.3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_ssim = -1.0
    start_epoch = 1
    ckpt_path = models_dir / f"cor_{model_name}.pt"
    last_path = models_dir / f"cor_{model_name}_last.pt"

    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_val_ssim = float(state.get("best_val_ssim", -1.0))
        start_epoch = int(state.get("epoch", 0)) + 1
        print(f"  [RESUME] Melanjutkan {model_name} dari epoch {start_epoch}/{epochs} (best_val_SSIM={best_val_ssim:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"{model_name} Ep {epoch}/{epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # Gunakan float32 penuh (stabil di RTX 3050 6GB, mencegah underflow float16 pada U-Net/SSIM)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader.dataset))
        val_psnr, val_ssim, _, _ = evaluate_corrector_dl(model, val_loader, device)

        marker = ""
        if val_ssim > best_val_ssim:
            best_val_ssim = val_ssim
            torch.save(
                {
                    "model_name": model_name,
                    "base": 32,
                    "val_ssim": best_val_ssim,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            marker = " *BEST*"

        # Simpan checkpoint terakhir tiap epoch agar bisa di-stop & di-resume kapan saja
        torch.save(
            {
                "model_name": model_name,
                "base": 32,
                "epoch": epoch,
                "best_val_ssim": best_val_ssim,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            last_path,
        )

        print(
            f"  Ep {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_PSNR={val_psnr:.2f} dB | val_SSIM={val_ssim:.4f}{marker}"
        )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    test_psnr, test_ssim, test_mae, vis = evaluate_corrector_dl(
        model, test_loader, device, collect_visuals=4
    )
    save_visual_grid(vis, model_name, results_dir / f"visual_{model_name}.png")
    print(f"[{model_name}] Test PSNR={test_psnr:.2f} dB | SSIM={test_ssim:.4f} | MAE={test_mae:.4f}")

    row = {
        "model": model_name,
        "type": "deep_learning",
        "val_ssim": best_val_ssim,
        "test_psnr": test_psnr,
        "test_ssim": test_ssim,
        "test_mae": test_mae,
    }
    return row, ckpt_path


def train_pix2pix(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    use_amp: bool,
    device: torch.device,
    models_dir: Path,
    results_dir: Path,
    resume: bool = False,
) -> Tuple[Dict[str, object], Path]:
    print("\n================ [Modul 2] Conditional GAN: pix2pix ================")
    gen = build_corrector("pix2pix", base=32).to(device)
    disc = PatchGANDiscriminator(in_ch=2, base=32).to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    l1_ssim = L1SSIMLoss(alpha_l1=0.7, alpha_ssim=0.3)

    lambda_recon = 100.0
    best_val_ssim = -1.0
    start_epoch = 1
    ckpt_path = models_dir / "cor_pix2pix.pt"
    last_path = models_dir / "cor_pix2pix_last.pt"

    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        gen.load_state_dict(state["gen"])
        disc.load_state_dict(state["disc"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        best_val_ssim = float(state.get("best_val_ssim", -1.0))
        start_epoch = int(state.get("epoch", 0)) + 1
        print(f"  [RESUME] Melanjutkan pix2pix dari epoch {start_epoch}/{epochs} (best_val_SSIM={best_val_ssim:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        gen.train()
        disc.train()
        g_losses, d_losses = [], []

        for x, y in tqdm(train_loader, desc=f"pix2pix Ep {epoch}/{epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # 1. Update Discriminator (float32 penuh agar GAN stabil)
            opt_d.zero_grad(set_to_none=True)
            fake = gen(x)
            pred_real = disc(x, y)
            pred_fake = disc(x, fake.detach())
            loss_d = 0.5 * (
                bce(pred_real, torch.ones_like(pred_real))
                + bce(pred_fake, torch.zeros_like(pred_fake))
            )
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
            opt_d.step()

            # 2. Update Generator
            opt_g.zero_grad(set_to_none=True)
            fake = gen(x)
            pred_fake = disc(x, fake)
            loss_adv = bce(pred_fake, torch.ones_like(pred_fake))
            loss_rec = l1_ssim(fake, y)
            loss_g = loss_adv + lambda_recon * loss_rec
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
            opt_g.step()

            g_losses.append(float(loss_g.item()))
            d_losses.append(float(loss_d.item()))

        val_psnr, val_ssim, _, _ = evaluate_corrector_dl(gen, val_loader, device)
        marker = ""
        if val_ssim > best_val_ssim:
            best_val_ssim = val_ssim
            torch.save(
                {
                    "model_name": "pix2pix",
                    "base": 32,
                    "val_ssim": best_val_ssim,
                    "state_dict": gen.state_dict(),
                },
                ckpt_path,
            )
            marker = " *BEST*"

        torch.save(
            {
                "model_name": "pix2pix",
                "base": 32,
                "epoch": epoch,
                "best_val_ssim": best_val_ssim,
                "gen": gen.state_dict(),
                "disc": disc.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
            },
            last_path,
        )

        print(
            f"  Ep {epoch:02d}/{epochs} | G={np.mean(g_losses):.3f} | D={np.mean(d_losses):.3f} | "
            f"val_PSNR={val_psnr:.2f} dB | val_SSIM={val_ssim:.4f}{marker}"
        )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    gen.load_state_dict(best_ckpt["state_dict"])
    test_psnr, test_ssim, test_mae, vis = evaluate_corrector_dl(
        gen, test_loader, device, collect_visuals=4
    )
    save_visual_grid(vis, "pix2pix", results_dir / "visual_pix2pix.png")
    print(f"[pix2pix] Test PSNR={test_psnr:.2f} dB | SSIM={test_ssim:.4f} | MAE={test_mae:.4f}")

    row = {
        "model": "pix2pix",
        "type": "conditional_gan",
        "val_ssim": best_val_ssim,
        "test_psnr": test_psnr,
        "test_ssim": test_ssim,
        "test_mae": test_mae,
    }
    return row, ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Modul 2: Motion Artifact Correction")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Daftar model, misal: nlm vanilla_unet res_attention_unet pix2pix",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Lanjutkan training dari checkpoint epoch terakhir (cor_<model>_last.pt)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)

    synth_dir = resolve_path(cfg, "synthetic_dir")
    models_dir = resolve_path(cfg, "models_dir")
    results_dir = resolve_path(cfg, "results_dir") / "correction"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = synth_dir / "synthetic_manifest.csv"
    if not manifest_path.exists():
        print(f"[ERROR] {manifest_path} belum ada. Jalankan dulu: python src/data/prepare_slices.py")
        sys.exit(1)

    df = pd.read_csv(manifest_path)
    cor_cfg = cfg["training"]["correction"]
    target_classes = list(cor_cfg["target_classes"])

    train_ds = SyntheticCorrectionDataset(df[df["split"] == "train"], PROJECT_ROOT, target_classes, augment=True)
    val_ds = SyntheticCorrectionDataset(df[df["split"] == "val"], PROJECT_ROOT, target_classes, augment=False)
    test_ds = SyntheticCorrectionDataset(df[df["split"] == "test"], PROJECT_ROOT, target_classes, augment=False)

    print(
        f"[INFO] Target kelas: {target_classes} | "
        f"Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)} pasangan"
    )

    epochs = args.epochs if args.epochs is not None else int(cor_cfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(cor_cfg["batch_size"])
    lr = float(cor_cfg["lr"])
    use_amp = bool(cfg["training"]["amp"])
    model_list = args.models if args.models else (["nlm"] + list(cor_cfg["models"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | AMP: {use_amp} | Epochs: {epochs} | Batch: {batch_size}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Hitung baseline "Tanpa Koreksi" (input langsung dibanding ground truth)
    raw_psnr, raw_ssim, raw_mae = [], [], []
    for i in range(min(len(test_ds), 400)):
        x_t, y_t = test_ds[i]
        p, s, m = compute_image_metrics(x_t.squeeze(0).numpy(), y_t.squeeze(0).numpy())
        raw_psnr.append(p)
        raw_ssim.append(s)
        raw_mae.append(m)
    summary_rows: List[Dict[str, object]] = [
        {
            "model": "no_correction (input)",
            "type": "reference",
            "val_ssim": float("nan"),
            "test_psnr": float(np.mean(raw_psnr)),
            "test_ssim": float(np.mean(raw_ssim)),
            "test_mae": float(np.mean(raw_mae)),
        }
    ]
    print(
        f"[Input Tanpa Koreksi] Test PSNR={np.mean(raw_psnr):.2f} dB | "
        f"SSIM={np.mean(raw_ssim):.4f} | MAE={np.mean(raw_mae):.4f}"
    )

    best_ssim = -1.0
    best_ckpt: Path | None = None

    for m_name in model_list:
        m = m_name.lower()
        if m == "nlm":
            summary_rows.append(evaluate_nlm_baseline(test_ds, results_dir))
        elif m == "pix2pix":
            row, ckpt_path = train_pix2pix(
                train_loader, val_loader, test_loader, epochs, lr, use_amp, device, models_dir, results_dir, resume=args.resume
            )
            summary_rows.append(row)
            if float(row["val_ssim"]) > best_ssim:
                best_ssim = float(row["val_ssim"])
                best_ckpt = ckpt_path
        else:
            row, ckpt_path = train_unet_model(
                m, train_loader, val_loader, test_loader, epochs, lr, use_amp, device, models_dir, results_dir, resume=args.resume
            )
            summary_rows.append(row)
            if float(row["val_ssim"]) > best_ssim:
                best_ssim = float(row["val_ssim"])
                best_ckpt = ckpt_path

    if best_ckpt is not None:
        dest = models_dir / "corrector_best.pt"
        shutil.copy2(best_ckpt, dest)
        print(f"\n[DONE] Model koreksi terbaik disalin ke: {dest} (Val SSIM={best_ssim:.4f})")

    comp_df = pd.DataFrame(summary_rows)
    comp_path = results_dir / "correction_comparison.csv"
    comp_df.to_csv(comp_path, index=False)
    print(f"[DONE] Tabel perbandingan tersimpan di: {comp_path}\n")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
