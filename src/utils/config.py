"""Utility untuk membaca configs/config.yaml dengan path relatif terhadap root proyek."""

from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Mengembalikan direktori root proyek (2 level di atas src/utils/config.py)."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Memuat file YAML konfigurasi dan menambahkan project_root."""
    root = get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "config.yaml"
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["project_root"] = str(root)
    return cfg


def resolve_path(cfg: Dict[str, Any], key: str) -> Path:
    """Mengubah path relatif dari cfg['paths'][key] menjadi absolute Path."""
    root = Path(cfg["project_root"])
    return root / cfg["paths"][key]
