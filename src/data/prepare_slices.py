"""Ekstraksi 2D axial slices dari volume 3D MR-ART, patient-level split, & simulasi k-space.

Menghasilkan:
1. data/processed/splits.csv               -> pembagian subjek train / val / test
2. data/processed/real_slices/<split>/     -> slice 2D asli (standard, headmotion1, headmotion2)
3. data/processed/real_manifest.csv        -> metadata slice asli + skor radiolog (jika ada)
4. data/synthetic/<split>/                 -> pasangan (clean, corrupted) 4 kelas k-space
5. data/synthetic/synthetic_manifest.csv   -> metadata lengkap untuk Modul 1 & Modul 2

Penggunaan:
    python src/data/prepare_slices.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.kspace_motion import generate_all_levels
from src.utils.config import load_config, resolve_path


def normalize_slice(img2d: np.ndarray) -> np.ndarray:
    """Normalisasi intensitas MRI secara robust ke rentang [0, 1] float32."""
    img = np.asarray(img2d, dtype=np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(img, 1.0))
    hi = float(np.percentile(img, 99.5))
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    img = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    return img.astype(np.float32)


def resize_2d(img2d: np.ndarray, target_size: int) -> np.ndarray:
    """Resize citra 2D ke (target_size, target_size) dengan interpolasi bilinear."""
    h, w = img2d.shape
    if h == target_size and w == target_size:
        return img2d
    out = zoom(img2d, (target_size / h, target_size / w), order=1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def parse_acquisition_type(filename: str) -> str:
    """Mendeteksi jenis scan MR-ART dari nama file BIDS."""
    lower = filename.lower()
    if "headmotion2" in lower or "hm2" in lower:
        return "headmotion2"
    if "headmotion1" in lower or "hm1" in lower:
        return "headmotion1"
    return "standard"


def load_radiologist_scores(raw_dir: Path) -> Dict[str, float]:
    """Membaca skor neuroradiolog dari derivatives/scores.tsv jika tersedia."""
    scores_map: Dict[str, float] = {}
    candidates = list(raw_dir.rglob("*score*.tsv")) + list(raw_dir.rglob("*score*.csv"))
    if not candidates:
        return scores_map

    score_file = candidates[0]
    sep = "\t" if score_file.suffix == ".tsv" else ","
    try:
        df = pd.read_csv(score_file, sep=sep)
        # Cari kolom nama scan & skor
        cols_lower = {c.lower(): c for c in df.columns}
        id_col = cols_lower.get("bids_name") or cols_lower.get("filename") or df.columns[0]
        score_col = cols_lower.get("score") or (df.columns[1] if len(df.columns) > 1 else None)
        if score_col:
            for _, row in df.iterrows():
                key = str(row[id_col]).replace(".nii.gz", "").strip()
                try:
                    scores_map[key] = float(row[score_col])
                except (ValueError, TypeError):
                    continue
    except Exception as exc:
        print(f"[WARN] Tidak bisa membaca file skor {score_file.name}: {exc}")

    return scores_map


def split_subjects(
    subjects: List[str], ratios: Dict[str, float], seed: int
) -> Dict[str, str]:
    """Membagi subjek menjadi train / val / test secara deterministik (anti data leakage)."""
    rng = np.random.default_rng(seed)
    shuffled = list(subjects)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * ratios["train"])))
    n_val = max(1, int(round(n * ratios["val"]))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = n - n_val - 1

    split_map: Dict[str, str] = {}
    for idx, sub in enumerate(shuffled):
        if idx < n_train:
            split_map[sub] = "train"
        elif idx < n_train + n_val:
            split_map[sub] = "val"
        else:
            split_map[sub] = "test"
    return split_map


def extract_axial_slices(
    nifti_path: Path,
    image_size: int,
    slice_range: List[float],
    slices_per_volume: int,
    min_brain_fraction: float,
) -> List[tuple[int, np.ndarray]]:
    """Memuat volume NIfTI (RAS canonical) dan mengekstrak axial slices informatif."""
    nii = nib.as_closest_canonical(nib.load(str(nifti_path)))
    vol = nii.get_fdata(dtype=np.float32)
    if vol.ndim != 3:
        return []

    depth = vol.shape[2]
    z_start = int(depth * slice_range[0])
    z_end = max(z_start + 1, int(depth * slice_range[1]))
    indices = np.linspace(z_start, z_end - 1, num=slices_per_volume, dtype=int)
    indices = np.unique(indices)

    results: List[tuple[int, np.ndarray]] = []
    for z in indices:
        sl = np.rot90(vol[:, :, int(z)])
        sl = normalize_slice(sl)
        brain_frac = float(np.mean(sl > 0.08))
        if brain_frac < min_brain_fraction:
            continue
        sl = resize_2d(sl, image_size)
        results.append((int(z), sl))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 2D MR-ART slices & k-space synthetic data")
    parser.add_argument("--config", type=str, default=None, help="Path ke config.yaml")
    parser.add_argument(
        "--skip-synthetic",
        action="store_true",
        help="Hanya ekstrak slice real MR-ART tanpa generate simulasi k-space",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    raw_dir = resolve_path(cfg, "raw_mrart")
    processed_dir = resolve_path(cfg, "processed_dir")
    synthetic_dir = resolve_path(cfg, "synthetic_dir")

    ds_cfg = cfg["dataset"]
    kspace_cfg = cfg["kspace_simulation"]

    if not raw_dir.exists():
        print(f"[ERROR] Folder raw MR-ART belum ada: {raw_dir}")
        print("Jalankan dulu: python src/data/download_mrart.py --max-subjects 30")
        sys.exit(1)

    subject_dirs = sorted(
        [p for p in raw_dir.iterdir() if p.is_dir() and re.match(r"^sub-[A-Za-z0-9]+$", p.name)]
    )
    if not subject_dirs:
        print(f"[ERROR] Tidak ditemukan folder sub-* di {raw_dir}")
        sys.exit(1)

    subjects = [p.name for p in subject_dirs]
    split_map = split_subjects(subjects, ds_cfg["split_ratios"], seed=seed)
    scores_map = load_radiologist_scores(raw_dir)

    processed_dir.mkdir(parents=True, exist_ok=True)
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    # Simpan tabel split per subjek
    splits_df = pd.DataFrame(
        [{"subject_id": s, "split": split_map[s]} for s in subjects]
    )
    splits_df.to_csv(processed_dir / "splits.csv", index=False)
    print(f"[INFO] Total subjek: {len(subjects)} | Split: {splits_df['split'].value_counts().to_dict()}")

    real_records: List[Dict[str, object]] = []
    synth_records: List[Dict[str, object]] = []

    for sub_idx, sub_dir in enumerate(subject_dirs, start=1):
        sub_id = sub_dir.name
        split = split_map[sub_id]
        anat_files = sorted((sub_dir / "anat").glob("*_T1w.nii.gz")) if (sub_dir / "anat").exists() else []
        if not anat_files:
            continue

        real_out_dir = processed_dir / "real_slices" / split / sub_id
        real_out_dir.mkdir(parents=True, exist_ok=True)

        synth_clean_dir = synthetic_dir / split / "clean"
        synth_corrupt_dir = synthetic_dir / split / "corrupted"
        if not args.skip_synthetic:
            synth_clean_dir.mkdir(parents=True, exist_ok=True)
            synth_corrupt_dir.mkdir(parents=True, exist_ok=True)

        for nii_path in anat_files:
            acq = parse_acquisition_type(nii_path.name)
            stem = nii_path.name.replace(".nii.gz", "")
            rad_score: Optional[float] = scores_map.get(stem)

            slices = extract_axial_slices(
                nifti_path=nii_path,
                image_size=int(ds_cfg["image_size"]),
                slice_range=ds_cfg["slice_range"],
                slices_per_volume=int(ds_cfg["slices_per_volume"]),
                min_brain_fraction=float(ds_cfg["min_brain_fraction"]),
            )

            for z_idx, sl in slices:
                real_fname = f"{stem}_z{z_idx:03d}.npy"
                real_path = real_out_dir / real_fname
                np.save(real_path, sl)

                real_records.append(
                    {
                        "subject_id": sub_id,
                        "split": split,
                        "acquisition": acq,
                        "radiologist_score": rad_score,
                        "slice_idx": z_idx,
                        "path": str(real_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    }
                )

                # Generate pasangan k-space 4 kelas dari scan bersih (standard)
                if not args.skip_synthetic and acq == "standard":
                    clean_fname = f"{sub_id}_z{z_idx:03d}_clean.npy"
                    clean_path = synth_clean_dir / clean_fname
                    np.save(clean_path, sl)

                    slice_seed = seed + sub_idx * 10000 + z_idx * 17
                    levels_out = generate_all_levels(sl, kspace_cfg=kspace_cfg, seed=slice_seed)
                    for cls_name, (cls_label, corrupted_sl) in levels_out.items():
                        corrupt_fname = f"{sub_id}_z{z_idx:03d}_{cls_name}.npy"
                        corrupt_path = synth_corrupt_dir / corrupt_fname
                        np.save(corrupt_path, corrupted_sl)

                        synth_records.append(
                            {
                                "subject_id": sub_id,
                                "split": split,
                                "slice_idx": z_idx,
                                "severity_name": cls_name,
                                "severity_label": cls_label,
                                "clean_path": str(clean_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                                "corrupted_path": str(corrupt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                            }
                        )

        if sub_idx % 5 == 0 or sub_idx == len(subject_dirs):
            print(f"  Diproses {sub_idx}/{len(subject_dirs)} subjek...")

    pd.DataFrame(real_records).to_csv(processed_dir / "real_manifest.csv", index=False)
    print(f"[DONE] Real slices tersimpan: {len(real_records)} baris -> {processed_dir / 'real_manifest.csv'}")

    if not args.skip_synthetic:
        pd.DataFrame(synth_records).to_csv(synthetic_dir / "synthetic_manifest.csv", index=False)
        print(
            f"[DONE] Synthetic k-space slices tersimpan: {len(synth_records)} baris -> "
            f"{synthetic_dir / 'synthetic_manifest.csv'}"
        )


if __name__ == "__main__":
    main()
