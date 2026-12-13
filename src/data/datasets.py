"""PyTorch Dataset classes untuk Modul 1 (Deteksi 4 Kelas) & Modul 2 (Koreksi Artifact)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SyntheticDetectionDataset(Dataset):
    """Dataset klasifikasi 4 kelas (clean, mild, moderate, severe) untuk Modul 1."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        project_root: Path,
        augment: bool = False,
    ) -> None:
        self.df = manifest_df.reset_index(drop=True)
        self.root = project_root
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img = np.load(self.root / row["corrupted_path"]).astype(np.float32)

        if self.augment and np.random.rand() < 0.5:
            img = np.fliplr(img).copy()

        # Konversi grayscale (H, W) -> 3-channel (3, H, W) untuk CNN pretrained ImageNet
        tensor = torch.from_numpy(img).unsqueeze(0).repeat(3, 1, 1)
        # Normalisasi standar ImageNet
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        label = int(row["severity_label"])
        return tensor, label


class SyntheticCorrectionDataset(Dataset):
    """Dataset pasangan (corrupted, clean) khusus kelas mild & moderate untuk Modul 2."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        project_root: Path,
        target_classes: Optional[List[str]] = None,
        augment: bool = False,
    ) -> None:
        df = manifest_df.copy()
        if target_classes:
            df = df[df["severity_name"].isin(target_classes)]
        self.df = df.reset_index(drop=True)
        self.root = project_root
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        corrupted = np.load(self.root / row["corrupted_path"]).astype(np.float32)
        clean = np.load(self.root / row["clean_path"]).astype(np.float32)

        if self.augment and np.random.rand() < 0.5:
            corrupted = np.fliplr(corrupted).copy()
            clean = np.fliplr(clean).copy()

        x = torch.from_numpy(corrupted).unsqueeze(0)  # (1, H, W) dalam [0, 1]
        y = torch.from_numpy(clean).unsqueeze(0)      # (1, H, W) dalam [0, 1]
        return x, y
