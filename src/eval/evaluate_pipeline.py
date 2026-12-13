"""Evaluasi End-to-End 2-Stage Pipeline, Grad-CAM, Uji Real MR-ART, & Repeat-Scan Reduction.

Menjawab seluruh rumusan masalah pada PPT:
1. Performa deteksi & visualisasi Grad-CAM (results/pipeline/gradcam_samples.png).
2. Performa koreksi pada data sintetis & uji dunia nyata MR-ART (results/pipeline/real_mrart_corrections.png).
3. Simulasi Repeat-Scan Reduction Rate (results/pipeline/repeat_scan_summary.json).

Penggunaan:
    python src/eval/evaluate_pipeline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifiers import build_classifier, get_gradcam_target_layer
from src.models.correctors import build_corrector
from src.utils.config import load_config, resolve_path


def preprocess_for_classifier(img: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((t - mean) / std).to(device)


@torch.no_grad()
def predict_class(
    clf: torch.nn.Module, img: np.ndarray, device: torch.device
) -> Tuple[int, np.ndarray]:
    x = preprocess_for_classifier(img, device)
    probs = torch.softmax(clf(x), dim=1).squeeze(0).cpu().numpy()
    return int(np.argmax(probs)), probs


@torch.no_grad()
def correct_image(
    cor: torch.nn.Module, img: np.ndarray, device: torch.device
) -> np.ndarray:
    x = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    out = cor(x).clamp(0.0, 1.0).squeeze().cpu().numpy()
    return out.astype(np.float32)


def compute_gradcam(
    clf: torch.nn.Module, model_name: str, img: np.ndarray, class_idx: int, device: torch.device
) -> np.ndarray:
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    target_layer = get_gradcam_target_layer(clf, model_name)

    h1 = target_layer.register_forward_hook(lambda _m, _i, o: activations.append(o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0].detach()))

    clf.zero_grad(set_to_none=True)
    x = preprocess_for_classifier(img, device)
    x.requires_grad_(True)
    logits = clf(x)
    score = logits[0, class_idx]
    score.backward()

    h1.remove()
    h2.remove()

    act = activations[0][0]   # (C, H, W)
    grad = gradients[0][0]    # (C, H, W)
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * act).sum(dim=0, keepdim=True)).unsqueeze(0)
    cam = F.interpolate(cam, size=img.shape, mode="bilinear", align_corners=False).squeeze().cpu().numpy()
    cam = cam - cam.min()
    if cam.max() > 1e-6:
        cam = cam / cam.max()
    return cam.astype(np.float32)


def main() -> None:
    cfg = load_config()
    models_dir = resolve_path(cfg, "models_dir")
    synth_dir = resolve_path(cfg, "synthetic_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    out_dir = resolve_path(cfg, "results_dir") / "pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf_path = models_dir / "classifier_best.pt"
    cor_path = models_dir / "corrector_best.pt"
    if not clf_path.exists() or not cor_path.exists():
        print("[ERROR] classifier_best.pt atau corrector_best.pt belum ada di folder models/.")
        print("Jalankan dulu train_detection.py dan train_correction.py.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Evaluasi End-to-End Pipeline di device: {device}")

    clf_ckpt = torch.load(clf_path, map_location=device, weights_only=False)
    classes: List[str] = clf_ckpt["classes"]
    clf_name: str = clf_ckpt["model_name"]
    clf = build_classifier(clf_name, num_classes=len(classes), pretrained=False).to(device)
    clf.load_state_dict(clf_ckpt["state_dict"])
    clf.eval()

    cor_ckpt = torch.load(cor_path, map_location=device, weights_only=False)
    cor_name: str = cor_ckpt["model_name"]
    cor = build_corrector(cor_name, base=int(cor_ckpt.get("base", 32))).to(device)
    cor.load_state_dict(cor_ckpt["state_dict"])
    cor.eval()

    print(f"[INFO] Modul 1: {clf_name} | Modul 2: {cor_name}")

    # -----------------------------------------------------------------------
    # 1. Simulasi Repeat-Scan Reduction pada Synthetic Test Set
    # -----------------------------------------------------------------------
    synth_df = pd.read_csv(synth_dir / "synthetic_manifest.csv")
    test_df = synth_df[synth_df["split"] == "test"].reset_index(drop=True)

    ssim_threshold = 0.85
    total_artifact_scans = 0
    routed_to_correction = 0
    rescued_by_ssim = 0
    rescued_by_reclass = 0
    recommended_rescan = 0
    psnr_before_list, psnr_after_list = [], []
    ssim_before_list, ssim_after_list = [], []

    gradcam_samples: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Pipeline Test"):
        x_img = np.load(PROJECT_ROOT / row["corrupted_path"]).astype(np.float32)
        y_img = np.load(PROJECT_ROOT / row["clean_path"]).astype(np.float32)
        true_cls = str(row["severity_name"])

        pred_idx, _ = predict_class(clf, x_img, device)
        pred_cls = classes[pred_idx]

        if true_cls not in gradcam_samples and pred_cls == true_cls:
            cam = compute_gradcam(clf, clf_name, x_img, pred_idx, device)
            gradcam_samples[true_cls] = (x_img, cam)

        if true_cls != "clean":
            total_artifact_scans += 1
            if pred_cls in ("mild", "moderate"):
                routed_to_correction += 1
                restored = correct_image(cor, x_img, device)

                p_bef = float(peak_signal_noise_ratio(y_img, x_img, data_range=1.0))
                s_bef = float(structural_similarity(y_img, x_img, data_range=1.0))
                p_aft = float(peak_signal_noise_ratio(y_img, restored, data_range=1.0))
                s_aft = float(structural_similarity(y_img, restored, data_range=1.0))

                psnr_before_list.append(p_bef)
                psnr_after_list.append(p_aft)
                ssim_before_list.append(s_bef)
                ssim_after_list.append(s_aft)

                if s_aft >= ssim_threshold:
                    rescued_by_ssim += 1
                re_idx, _ = predict_class(clf, restored, device)
                if classes[re_idx] == "clean":
                    rescued_by_reclass += 1
            elif pred_cls == "severe":
                recommended_rescan += 1

    reduction_ssim_pct = 100.0 * rescued_by_ssim / max(1, total_artifact_scans)
    reduction_reclass_pct = 100.0 * rescued_by_reclass / max(1, total_artifact_scans)

    summary = {
        "classifier_model": clf_name,
        "corrector_model": cor_name,
        "test_total_slices": int(len(test_df)),
        "total_artifact_slices_needing_rescan_without_system": int(total_artifact_scans),
        "routed_to_correction": int(routed_to_correction),
        "recommended_rescan_severe": int(recommended_rescan),
        "rescued_ssim_ge_085": int(rescued_by_ssim),
        "repeat_scan_reduction_rate_ssim_pct": round(reduction_ssim_pct, 2),
        "rescued_reclassified_clean": int(rescued_by_reclass),
        "repeat_scan_reduction_rate_reclass_pct": round(reduction_reclass_pct, 2),
        "mean_psnr_before_db": round(float(np.mean(psnr_before_list)) if psnr_before_list else 0.0, 2),
        "mean_psnr_after_db": round(float(np.mean(psnr_after_list)) if psnr_after_list else 0.0, 2),
        "mean_ssim_before": round(float(np.mean(ssim_before_list)) if ssim_before_list else 0.0, 4),
        "mean_ssim_after": round(float(np.mean(ssim_after_list)) if ssim_after_list else 0.0, 4),
    }

    with open(out_dir / "repeat_scan_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame([summary]).to_csv(out_dir / "repeat_scan_summary.csv", index=False)

    print("\n================ HASIL SIMULASI REPEAT-SCAN REDUCTION ================")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # Simpan visualisasi Grad-CAM
    if gradcam_samples:
        ordered = [c for c in classes if c in gradcam_samples]
        fig, axes = plt.subplots(2, len(ordered), figsize=(3.5 * len(ordered), 6.5))
        for i, c in enumerate(ordered):
            im, cam = gradcam_samples[c]
            axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[0, i].set_title(f"Input: {c.upper()}")
            axes[0, i].axis("off")

            axes[1, i].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[1, i].imshow(cam, cmap="jet", alpha=0.45)
            axes[1, i].set_title(f"Grad-CAM ({c})")
            axes[1, i].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "gradcam_samples.png", dpi=150)
        plt.close(fig)
        print(f"[DONE] Grad-CAM tersimpan di: {out_dir / 'gradcam_samples.png'}")

    # -----------------------------------------------------------------------
    # 2. Uji Generalisasi pada Data Real MR-ART (Test Split)
    # -----------------------------------------------------------------------
    real_manifest = proc_dir / "real_manifest.csv"
    if real_manifest.exists():
        real_df = pd.read_csv(real_manifest)
        real_test = real_df[real_df["split"] == "test"].reset_index(drop=True)
        preds_real = []
        real_vis = []

        for _, row in tqdm(real_test.iterrows(), total=len(real_test), desc="Real MR-ART Test"):
            im = np.load(PROJECT_ROOT / row["path"]).astype(np.float32)
            p_idx, _ = predict_class(clf, im, device)
            p_cls = classes[p_idx]
            preds_real.append(p_cls)

            if row["acquisition"] == "headmotion1" and len(real_vis) < 4:
                restored = correct_image(cor, im, device)
                real_vis.append((row["subject_id"], p_cls, im, restored))

        real_test["predicted_class"] = preds_real
        ct = pd.crosstab(real_test["acquisition"], real_test["predicted_class"])
        ct.to_csv(out_dir / "real_mrart_crosstab.csv")
        print("\n================ UJI GENERALISASI DATA REAL MR-ART ================")
        print(ct)

        if real_vis:
            fig, axes = plt.subplots(len(real_vis), 3, figsize=(9.5, 3.0 * len(real_vis)))
            if len(real_vis) == 1:
                axes = np.expand_dims(axes, axis=0)
            for r, (sub, p_cls, im, res) in enumerate(real_vis):
                diff = np.clip(np.abs(im - res) * 5.0, 0.0, 1.0)
                axes[r, 0].imshow(im, cmap="gray", vmin=0, vmax=1)
                axes[r, 0].set_title(f"{sub} Real HM1 (Pred: {p_cls})")
                axes[r, 1].imshow(res, cmap="gray", vmin=0, vmax=1)
                axes[r, 1].set_title(f"Koreksi ({cor_name})")
                axes[r, 2].imshow(diff, cmap="hot", vmin=0, vmax=1)
                axes[r, 2].set_title("Perubahan (5x)")
                for c in range(3):
                    axes[r, c].axis("off")
            plt.tight_layout()
            fig.savefig(out_dir / "real_mrart_corrections.png", dpi=150)
            plt.close(fig)
            print(f"[DONE] Visualisasi koreksi real MR-ART: {out_dir / 'real_mrart_corrections.png'}")


if __name__ == "__main__":
    main()
