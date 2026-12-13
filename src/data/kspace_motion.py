"""Simulasi motion artifact MRI sintetis pada domain k-space (2D FFT).

Meniru pergerakan kepala pasien selama akuisisi garis phase-encoding di k-space,
menghasilkan efek ghosting, ringing, dan blurring realistis dalam 4 tingkat:
- clean (0)
- mild (1)
- moderate (2)
- severe (3)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import rotate, shift


def _sample_range(rng: np.random.Generator, val: Any, is_int: bool = False) -> float | int:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        if is_int:
            return int(rng.integers(int(val[0]), int(val[1]) + 1))
        return float(rng.uniform(float(val[0]), float(val[1])))
    return int(val) if is_int else float(val)


def simulate_kspace_motion(
    clean_img: np.ndarray,
    level_cfg: Dict[str, Any],
    rng: np.random.Generator,
    phase_axis: int = 0,
) -> np.ndarray:
    """Menerapkan simulasi motion artifact di domain k-space pada citra 2D [0, 1].

    Args:
        clean_img: Array 2D float32/float64 bernilai [0, 1].
        level_cfg: Dictionary parameter dari config.yaml['kspace_simulation']['levels'][level].
        rng: NumPy random generator agar eksperimen reproducible.
        phase_axis: Sumbu phase-encoding (0 = baris/vertikal, 1 = kolom/horizontal).

    Returns:
        Array 2D float32 bernilai [0, 1] yang telah diberi motion artifact.
    """
    img = np.asarray(clean_img, dtype=np.float32)
    num_motions = int(_sample_range(rng, level_cfg.get("num_motions", 0), is_int=True))
    if num_motions <= 0:
        return img.copy()

    h, w = img.shape
    n_lines = h if phase_axis == 0 else w
    corrupt_frac = float(_sample_range(rng, level_cfg.get("corrupt_fraction", 0.2)))
    total_corrupt_lines = max(4, int(round(n_lines * corrupt_frac)))
    lines_per_motion = max(2, total_corrupt_lines // num_motions)

    kspace = np.fft.fftshift(np.fft.fft2(img))
    center = n_lines // 2
    # Untuk level ringan/sedang, jaga garis DC pusat agar kontras global tidak hancur total
    protect_center = corrupt_frac < 0.46
    center_guard = max(2, int(n_lines * 0.03))

    for _ in range(num_motions):
        max_tx = float(_sample_range(rng, level_cfg.get("max_translation_px", 2.0)))
        max_rot = float(_sample_range(rng, level_cfg.get("max_rotation_deg", 2.0)))

        dx = float(rng.uniform(-max_tx, max_tx))
        dy = float(rng.uniform(-max_tx, max_tx))
        angle = float(rng.uniform(-max_rot, max_rot))

        moved = rotate(img, angle=angle, reshape=False, order=1, mode="nearest")
        moved = shift(moved, shift=(dy, dx), order=1, mode="nearest")
        moved_kspace = np.fft.fftshift(np.fft.fft2(moved))

        start = int(rng.integers(0, max(1, n_lines - lines_per_motion)))
        end = min(n_lines, start + lines_per_motion)

        if protect_center:
            # Lewati pita tipis tepat di pusat k-space
            indices = [
                i for i in range(start, end) if abs(i - center) > center_guard
            ]
        else:
            indices = list(range(start, end))

        if not indices:
            continue

        if phase_axis == 0:
            kspace[indices, :] = moved_kspace[indices, :]
        else:
            kspace[:, indices] = moved_kspace[:, indices]

    reconstructed = np.abs(np.fft.ifft2(np.fft.ifftshift(kspace))).astype(np.float32)
    # Normalisasi lembut mengikuti skala citra asli
    max_val = float(np.percentile(reconstructed, 99.8))
    if max_val > 1e-6:
        reconstructed = np.clip(reconstructed / max_val, 0.0, 1.0)
    return reconstructed


def generate_all_levels(
    clean_img: np.ndarray,
    kspace_cfg: Dict[str, Any],
    seed: int,
) -> Dict[str, Tuple[int, np.ndarray]]:
    """Menghasilkan 4 versi citra (clean, mild, moderate, severe) dari 1 slice bersih."""
    classes = kspace_cfg["classes"]
    levels = kspace_cfg["levels"]
    outputs: Dict[str, Tuple[int, np.ndarray]] = {}

    for label_idx, cls_name in enumerate(classes):
        rng = np.random.default_rng(seed + label_idx * 1009)
        phase_axis = int(rng.integers(0, 2))
        corrupted = simulate_kspace_motion(
            clean_img=clean_img,
            level_cfg=levels[cls_name],
            rng=rng,
            phase_axis=phase_axis,
        )
        outputs[cls_name] = (label_idx, corrupted)

    return outputs
