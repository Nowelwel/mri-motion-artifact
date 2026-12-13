"""Training & Perbandingan Modul 1 — Deteksi & Grading Motion Artifact (4 Kelas).

Model yang dibandingkan:
- Baseline ML Klasik : xgboost (fitur IQA: Laplacian, Sobel/Tenengrad, Entropy, FFT)
- Deep Learning      : efficientnet_b0, resnet50, densenet121 (transfer learning timm)

Output:
- models/det_<model>.pt
- models/classifier_best.pt                   (otomatis dipilih berdasarkan Val Macro F1 terbaik)
- results/detection/detection_comparison.csv  (tabel metrik semua model)
- results/detection/cm_<model>.png            (Confusion Matrix tiap model)

Penggunaan:
    python src/train/train_detection.py
    python src/train/train_detection.py --models xgboost efficientnet_b0 --epochs 15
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
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datasets import SyntheticDetectionDataset
from src.models.classifiers import build_classifier, extract_iqa_features
from src.utils.config import load_config, resolve_path


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, classes: List[str], title: str, out_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    try:
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {"accuracy": acc, "macro_f1": f1, "roc_auc": auc}


# ---------------------------------------------------------------------------
# 1. Baseline Klasik: XGBoost + Fitur IQA
# ---------------------------------------------------------------------------
def train_xgboost_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    classes: List[str],
    models_dir: Path,
    results_dir: Path,
    seed: int,
) -> Dict[str, object]:
    print("\n================ [Modul 1] Baseline: XGBoost + Fitur IQA ================")

    def build_xy(df: pd.DataFrame, desc: str) -> Tuple[np.ndarray, np.ndarray]:
        feats = []
        for p in tqdm(df["corrupted_path"].tolist(), desc=desc, leave=False):
            img = np.load(PROJECT_ROOT / p).astype(np.float32)
            feats.append(extract_iqa_features(img))
        return np.vstack(feats), df["severity_label"].to_numpy(dtype=np.int64)

    X_train, y_train = build_xy(train_df, "IQA Train")
    X_val, y_val = build_xy(val_df, "IQA Val")
    X_test, y_test = build_xy(test_df, "IQA Test")

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(classes),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_prob = clf.predict_proba(X_val)
    val_pred = np.argmax(val_prob, axis=1)
    val_m = compute_metrics(y_val, val_pred, val_prob)

    test_prob = clf.predict_proba(X_test)
    test_pred = np.argmax(test_prob, axis=1)
    test_m = compute_metrics(y_test, test_pred, test_prob)

    clf.save_model(str(models_dir / "det_xgboost.json"))
    save_confusion_matrix(
        y_test,
        test_pred,
        classes,
        f"XGBoost Baseline (Test Acc={test_m['accuracy']:.3f}, F1={test_m['macro_f1']:.3f})",
        results_dir / "cm_xgboost.png",
    )

    print(
        f"[XGBoost] Val F1={val_m['macro_f1']:.4f} | "
        f"Test Acc={test_m['accuracy']:.4f}, Macro F1={test_m['macro_f1']:.4f}, AUC={test_m['roc_auc']:.4f}"
    )
    return {
        "model": "xgboost",
        "type": "classical_ml",
        "val_macro_f1": val_m["macro_f1"],
        "test_accuracy": test_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "test_roc_auc": test_m["roc_auc"],
    }


# ---------------------------------------------------------------------------
# 2. Deep Learning Classifiers (EfficientNet / ResNet / DenseNet)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_dl(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_y, all_pred, all_prob = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        all_y.append(y.numpy())
        all_pred.append(preds)
        all_prob.append(probs)
    return np.concatenate(all_y), np.concatenate(all_pred), np.vstack(all_prob)


def train_dl_classifier(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    classes: List[str],
    epochs: int,
    lr: float,
    use_amp: bool,
    device: torch.device,
    models_dir: Path,
    results_dir: Path,
) -> Tuple[Dict[str, object], Path]:
    print(f"\n================ [Modul 1] Deep Learning: {model_name} ================")
    model = build_classifier(model_name=model_name, num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    best_val_f1 = -1.0
    ckpt_path = models_dir / f"det_{model_name}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"{model_name} Ep {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader.dataset))
        yv, pv, probv = evaluate_dl(model, val_loader, device)
        val_m = compute_metrics(yv, pv, probv)

        marker = ""
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            torch.save(
                {
                    "model_name": model_name,
                    "classes": classes,
                    "val_macro_f1": best_val_f1,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            marker = " *BEST*"

        print(
            f"  Ep {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_acc={val_m['accuracy']:.4f} | val_f1={val_m['macro_f1']:.4f}{marker}"
        )

    # Uji checkpoint terbaik pada test set
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    yt, pt, probt = evaluate_dl(model, test_loader, device)
    test_m = compute_metrics(yt, pt, probt)

    save_confusion_matrix(
        yt,
        pt,
        classes,
        f"{model_name} (Test Acc={test_m['accuracy']:.3f}, F1={test_m['macro_f1']:.3f})",
        results_dir / f"cm_{model_name}.png",
    )

    print(
        f"[{model_name}] Test Acc={test_m['accuracy']:.4f}, "
        f"Macro F1={test_m['macro_f1']:.4f}, AUC={test_m['roc_auc']:.4f}"
    )
    row = {
        "model": model_name,
        "type": "deep_learning",
        "val_macro_f1": best_val_f1,
        "test_accuracy": test_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "test_roc_auc": test_m["roc_auc"],
    }
    return row, ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Modul 1: Motion Artifact Detection (4 Kelas)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Daftar model, misal: xgboost efficientnet_b0 resnet50 densenet121",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)

    synth_dir = resolve_path(cfg, "synthetic_dir")
    models_dir = resolve_path(cfg, "models_dir")
    results_dir = resolve_path(cfg, "results_dir") / "detection"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = synth_dir / "synthetic_manifest.csv"
    if not manifest_path.exists():
        print(f"[ERROR] {manifest_path} belum ada. Jalankan dulu: python src/data/prepare_slices.py")
        sys.exit(1)

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    classes = cfg["kspace_simulation"]["classes"]

    print(f"[INFO] Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)} slices")

    det_cfg = cfg["training"]["detection"]
    epochs = args.epochs if args.epochs is not None else int(det_cfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(det_cfg["batch_size"])
    lr = float(det_cfg["lr"])
    use_amp = bool(cfg["training"]["amp"])
    model_list = args.models if args.models else (["xgboost"] + list(det_cfg["models"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | AMP: {use_amp} | Epochs: {epochs} | Batch: {batch_size}")

    train_loader = DataLoader(
        SyntheticDetectionDataset(train_df, PROJECT_ROOT, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        SyntheticDetectionDataset(val_df, PROJECT_ROOT, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        SyntheticDetectionDataset(test_df, PROJECT_ROOT, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    summary_rows: List[Dict[str, object]] = []
    best_dl_f1 = -1.0
    best_dl_ckpt: Path | None = None

    for m_name in model_list:
        if m_name.lower() == "xgboost":
            row = train_xgboost_baseline(train_df, val_df, test_df, classes, models_dir, results_dir, seed)
            summary_rows.append(row)
        else:
            row, ckpt_path = train_dl_classifier(
                model_name=m_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                classes=classes,
                epochs=epochs,
                lr=lr,
                use_amp=use_amp,
                device=device,
                models_dir=models_dir,
                results_dir=results_dir,
            )
            summary_rows.append(row)
            if float(row["val_macro_f1"]) > best_dl_f1:
                best_dl_f1 = float(row["val_macro_f1"])
                best_dl_ckpt = ckpt_path

    if best_dl_ckpt is not None:
        dest = models_dir / "classifier_best.pt"
        shutil.copy2(best_dl_ckpt, dest)
        print(f"\n[DONE] Model klasifikasi terbaik disalin ke: {dest} (Val Macro F1={best_dl_f1:.4f})")

    comp_df = pd.DataFrame(summary_rows)
    comp_path = results_dir / "detection_comparison.csv"
    comp_df.to_csv(comp_path, index=False)
    print(f"[DONE] Tabel perbandingan tersimpan di: {comp_path}\n")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
