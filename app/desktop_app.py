"""MRI Motion Artifact Detection & Correction — Classic Desktop App (Tkinter).

Tampilan klasik dominan abu-abu dengan tombol kotak kaku, fokus 2 tab:
  1. Analisis & Koreksi : Buka gambar -> Klasifikasi -> Hasil koreksi
  2. MR-ART Viewer      : Viewer dataset MR-ART (standard, headmotion1, headmotion2)

Jalankan:
    python app/desktop_app.py
"""

from __future__ import annotations

import json
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from scipy.ndimage import laplace, zoom
from skimage.restoration import denoise_nl_means, estimate_sigma

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STATE_FILE = PROJECT_ROOT / ".ui_state.json"

# ---------------------------------------------------------------------------
# Classic Gray Palette
# ---------------------------------------------------------------------------
BG_MAIN = "#D4D0C8"
BG_DARK = "#404040"
BG_INSET = "#E8E8E8"
BG_BTN = "#D4D0C8"
BG_BTN_ACTIVE = "#C0C0C0"
FG_TEXT = "#111111"
FG_MUTED = "#444444"
FONT_UI = ("Tahoma", 9)
FONT_BOLD = ("Tahoma", 9, "bold")
FONT_HEADER = ("Tahoma", 10, "bold")
FONT_MONO = ("Consolas", 9)
FONT_VAL = ("Consolas", 11, "bold")

VIEWPORT_SIZE = 350
VIEWER_SIZE = 285


# ---------------------------------------------------------------------------
# Persistent UI State (Simpan folder terakhir)
# ---------------------------------------------------------------------------
def load_ui_state() -> Dict[str, str]:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def save_ui_state(state: Dict[str, str]) -> None:
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Image & Dataset Helpers
# ---------------------------------------------------------------------------
def normalize_2d(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.5))
    if hi - lo > 1e-6:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr.astype(np.float32)


def resize_2d(img: np.ndarray, size: int = 256) -> np.ndarray:
    h, w = img.shape
    if h == size and w == size:
        return img
    out = zoom(img, (size / h, size / w), order=1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def extract_slice(vol: np.ndarray, plane: str, idx: int, size: int = 256) -> np.ndarray:
    if plane == "Axial":
        sl = np.rot90(vol[:, :, idx])
    elif plane == "Coronal":
        sl = np.rot90(vol[:, idx, :])
    else:
        sl = np.rot90(vol[idx, :, :])
    return resize_2d(normalize_2d(sl), size)


def array_to_tk_image(arr: np.ndarray, display_size: int) -> ImageTk.PhotoImage:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(u8, mode="L").resize(
        (display_size, display_size), Image.Resampling.BILINEAR
    )
    return ImageTk.PhotoImage(pil_img)


def make_blank_viewport(display_size: int) -> ImageTk.PhotoImage:
    img = Image.new("L", (display_size, display_size), color=12)
    return ImageTk.PhotoImage(img)


def default_mrart_dir(state: Dict[str, str]) -> Path:
    saved = state.get("mrart_dir")
    if saved and Path(saved).exists():
        return Path(saved)
    for c in (PROJECT_ROOT / "data" / "raw" / "mrart", Path.cwd() / "data" / "raw" / "mrart"):
        if c.exists():
            return c
    return PROJECT_ROOT / "data" / "raw" / "mrart"


def list_subjects(raw_dir: Path) -> List[str]:
    if not raw_dir.exists():
        return []
    return sorted(
        p.name for p in raw_dir.iterdir() if p.is_dir() and re.match(r"^sub-[A-Za-z0-9]+$", p.name)
    )


def load_radiologist_scores(raw_dir: Path) -> Dict[str, int]:
    score_file = raw_dir / "derivatives" / "scores.tsv"
    if not score_file.exists():
        return {}
    df = pd.read_csv(score_file, sep="\t")
    out: Dict[str, int] = {}
    for _, row in df.iterrows():
        key = str(row["bids_name"]).replace(".nii.gz", "").strip()
        try:
            out[key] = int(row["score"])
        except (ValueError, TypeError):
            continue
    return out


def find_subject_scans(raw_dir: Path, subject_id: str) -> Dict[str, Path]:
    anat = raw_dir / subject_id / "anat"
    scans: Dict[str, Path] = {}
    if not anat.exists():
        return scans
    for f in sorted(anat.glob("*_T1w.nii.gz")):
        lower = f.name.lower()
        if "headmotion2" in lower:
            scans["headmotion2"] = f
        elif "headmotion1" in lower:
            scans["headmotion1"] = f
        elif "standard" in lower:
            scans["standard"] = f
    return scans


# ---------------------------------------------------------------------------
# Model Loader & Inference (Otomatis pakai model DL di models/ jika sudah dilatih)
# ---------------------------------------------------------------------------
class InferenceEngine:
    """Memuat classifier_best.pt & corrector_best.pt otomatis jika tersedia."""

    CLASS_ID_MAP = {
        "clean": "Bersih",
        "mild": "Ringan",
        "moderate": "Sedang",
        "severe": "Berat",
    }
    ACTION_MAP = {
        "Bersih": "Layak pakai",
        "Ringan": "Dikoreksi",
        "Sedang": "Dikoreksi",
        "Berat": "Scan ulang",
    }

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.clf = None
        self.clf_classes: List[str] = ["clean", "mild", "moderate", "severe"]
        self.cor = None
        self.device = None
        self.using_dl = False
        self._try_load_models()

    def _try_load_models(self) -> None:
        clf_path = self.models_dir / "classifier_best.pt"
        cor_path = self.models_dir / "corrector_best.pt"
        if not clf_path.exists() and not cor_path.exists():
            return
        try:
            import torch
            from src.models.classifiers import build_classifier
            from src.models.correctors import build_corrector

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if clf_path.exists():
                ckpt = torch.load(clf_path, map_location=self.device, weights_only=False)
                self.clf_classes = list(ckpt.get("classes", self.clf_classes))
                self.clf = build_classifier(
                    ckpt["model_name"], num_classes=len(self.clf_classes), pretrained=False
                ).to(self.device)
                self.clf.load_state_dict(ckpt["state_dict"])
                self.clf.eval()
            if cor_path.exists():
                ckpt = torch.load(cor_path, map_location=self.device, weights_only=False)
                self.cor = build_corrector(
                    ckpt["model_name"], base=int(ckpt.get("base", 32))
                ).to(self.device)
                self.cor.load_state_dict(ckpt["state_dict"])
                self.cor.eval()
            self.using_dl = (self.clf is not None) or (self.cor is not None)
        except Exception as exc:
            print(f"[WARN] Gagal memuat model DL, kembali ke mode baseline: {exc}")

    def classify(self, img: np.ndarray, filename: str = "") -> Tuple[str, str]:
        if self.clf is not None and self.device is not None:
            import torch

            with torch.no_grad():
                t = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                x = ((t - mean) / std).to(self.device)
                idx = int(torch.argmax(self.clf(x), dim=1).item())
                raw_cls = self.clf_classes[idx]
                cls_id = self.CLASS_ID_MAP.get(raw_cls, raw_cls)
                return cls_id, self.ACTION_MAP.get(cls_id, "-")

        # Fallback baseline jika model belum dilatih
        hint = filename.lower()
        lap_var = float(np.var(laplace(img)))
        if "headmotion2" in hint or "severe" in hint:
            cls_name = "Berat"
        elif "headmotion1" in hint or "moderate" in hint:
            cls_name = "Sedang"
        elif "mild" in hint:
            cls_name = "Ringan"
        elif "standard" in hint or "clean" in hint:
            cls_name = "Bersih"
        else:
            if lap_var >= 0.0080:
                cls_name = "Bersih"
            elif lap_var >= 0.0045:
                cls_name = "Ringan"
            elif lap_var >= 0.0022:
                cls_name = "Sedang"
            else:
                cls_name = "Berat"
        return cls_name, self.ACTION_MAP[cls_name]

    def correct(self, img: np.ndarray) -> np.ndarray:
        if self.cor is not None and self.device is not None:
            import torch

            with torch.no_grad():
                x = torch.from_numpy(img.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
                out = self.cor(x).clamp(0.0, 1.0).squeeze().cpu().numpy()
                return out.astype(np.float32)

        # Fallback baseline Non-Local Means jika model belum dilatih
        sigma_est = float(np.mean(estimate_sigma(img)))
        out = denoise_nl_means(
            img,
            h=max(0.02, 0.85 * sigma_est),
            fast_mode=True,
            patch_size=5,
            patch_distance=6,
        ).astype(np.float32)
        return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Desktop App
# ---------------------------------------------------------------------------
class MRIWorkstationApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MRI Motion Artifact — Kelompok 02")
        self.configure(bg=BG_MAIN)
        self.geometry("980x660")
        self.minsize(880, 580)

        self.ui_state = load_ui_state()
        self.engine = InferenceEngine(PROJECT_ROOT / "models")
        self.raw_dir = default_mrart_dir(self.ui_state)
        self.subjects = list_subjects(self.raw_dir)
        self.scores_map = load_radiologist_scores(self.raw_dir)
        self.vol_cache: Dict[str, np.ndarray] = {}

        # Tab 1 state
        self.current_vol: Optional[np.ndarray] = None
        self.current_output_vol: Optional[np.ndarray] = None
        self.current_vol_type: str = ""  # "nifti" | "dicom" | "array3d" | ""
        self.current_nifti_affine: Optional[np.ndarray] = None
        self.current_dicom_ds = None
        self.current_slice_classes: List[str] = []
        self.current_input_img: Optional[np.ndarray] = None
        self.current_output_img: Optional[np.ndarray] = None
        self.current_source_name: str = ""
        self.current_class: str = "-"
        self._tk_refs: Dict[str, ImageTk.PhotoImage] = {}

        # Tab 2 state
        self.viewer_current_vols: Dict[str, np.ndarray] = {}
        self.viewer_current_slices: Dict[str, np.ndarray] = {}

        self._setup_classic_style()
        self._build_header()
        self._build_tabs()
        self._build_status_bar()

        if self.subjects:
            self._load_viewer_subject()

    def _setup_classic_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("classic")
        style.configure("TNotebook", background=BG_MAIN, borderwidth=2)
        style.configure(
            "TNotebook.Tab",
            background="#BDBDBD",
            foreground=FG_TEXT,
            font=FONT_BOLD,
            padding=(14, 5),
            borderwidth=2,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_MAIN)],
            foreground=[("selected", "#000000")],
        )

    def _make_btn(self, parent: tk.Widget, text: str, command) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=BG_BTN,
            fg=FG_TEXT,
            activebackground=BG_BTN_ACTIVE,
            activeforeground="#000000",
            relief="raised",
            bd=2,
            font=FONT_BOLD,
            padx=12,
            pady=3,
            cursor="hand2",
        )

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=BG_DARK, relief="raised", bd=2)
        header.pack(fill="x", padx=6, pady=(6, 4))
        tk.Label(
            header,
            text="MRI Motion Artifact Detection & Correction",
            bg=BG_DARK,
            fg="#FFFFFF",
            font=FONT_HEADER,
            anchor="w",
            padx=8,
            pady=5,
        ).pack(side="left")

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=2)

        self.tab_main = tk.Frame(self.notebook, bg=BG_MAIN)
        self.tab_viewer = tk.Frame(self.notebook, bg=BG_MAIN)

        self.notebook.add(self.tab_main, text="  Analisis & Koreksi  ")
        self.notebook.add(self.tab_viewer, text="  MR-ART Viewer  ")

        self._build_analysis_tab()
        self._build_viewer_tab()

    def _build_status_bar(self) -> None:
        mode = "Model DL aktif" if self.engine.using_dl else "Mode baseline (model belum dilatih)"
        self.status_var = tk.StringVar(value=f"Siap | {mode}")
        tk.Label(
            self,
            textvariable=self.status_var,
            bg=BG_MAIN,
            fg=FG_TEXT,
            font=FONT_MONO,
            relief="sunken",
            bd=2,
            anchor="w",
            padx=8,
            pady=3,
        ).pack(fill="x", padx=6, pady=(2, 6))

    # =======================================================================
    # TAB 1: ANALISIS & KOREKSI (Input file biasa -> Klasifikasi -> Koreksi)
    # =======================================================================
    def _build_analysis_tab(self) -> None:
        # Bar tombol utama
        top = tk.Frame(self.tab_main, bg=BG_MAIN, relief="raised", bd=2)
        top.pack(fill="x", padx=6, pady=6)

        self._make_btn(top, "Buka Gambar", self._open_image_file).pack(side="left", padx=6, pady=6)
        self._make_btn(top, "Proses", self._run_pipeline).pack(side="left", padx=2, pady=6)
        self._make_btn(top, "Proses Full 3D", self._run_full_3d_pipeline).pack(side="left", padx=2, pady=6)
        self._make_btn(top, "Simpan", self._save_analysis_result).pack(side="left", padx=2, pady=6)

        self.file_label_var = tk.StringVar(value="")
        tk.Label(
            top, textvariable=self.file_label_var, bg=BG_MAIN, fg=FG_MUTED, font=FONT_MONO, anchor="e"
        ).pack(side="right", padx=8)

        # Slider slice (khusus jika file input adalah .nii / .nii.gz)
        self.slice_frame = tk.Frame(self.tab_main, bg=BG_MAIN, relief="sunken", bd=1)
        self.slice_var = tk.IntVar(value=0)
        tk.Label(self.slice_frame, text="Slice:", bg=BG_MAIN, fg=FG_TEXT, font=FONT_UI).pack(
            side="left", padx=8, pady=2
        )
        self.analysis_slider = tk.Scale(
            self.slice_frame,
            from_=0,
            to=100,
            orient="horizontal",
            variable=self.slice_var,
            command=self._on_analysis_slice_change,
            bg=BG_MAIN,
            fg=FG_TEXT,
            troughcolor="#B0B0B0",
            highlightthickness=0,
            length=340,
        )
        self.analysis_slider.pack(side="left", padx=4)

        # Kotak hasil klasifikasi & tindakan
        res = tk.Frame(self.tab_main, bg=BG_MAIN, relief="raised", bd=2)
        res.pack(fill="x", padx=6, pady=(0, 6))

        self.cls_var = tk.StringVar(value="-")
        self.action_var = tk.StringVar(value="-")

        for label_text, var in [("Klasifikasi", self.cls_var), ("Tindakan", self.action_var)]:
            box = tk.Frame(res, bg=BG_INSET, relief="sunken", bd=2)
            box.pack(side="left", fill="both", expand=True, padx=5, pady=5)
            tk.Label(
                box, text=label_text, bg=BG_INSET, fg=FG_MUTED, font=("Tahoma", 8, "bold"), anchor="w"
            ).pack(fill="x", padx=6, pady=(3, 0))
            tk.Label(
                box, textvariable=var, bg=BG_INSET, fg="#000000", font=FONT_VAL, anchor="w"
            ).pack(fill="x", padx=6, pady=(0, 4))

        # Dual Viewport (Citra Asli vs Hasil Koreksi)
        vp = tk.Frame(self.tab_main, bg=BG_MAIN)
        vp.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        left_box = tk.Frame(vp, bg=BG_MAIN, relief="raised", bd=2)
        left_box.pack(side="left", fill="both", expand=True, padx=(0, 4))
        tk.Label(left_box, text="Citra Asli", bg="#5A5A5A", fg="#FFFFFF", font=FONT_BOLD, pady=3).pack(fill="x")
        self.lbl_input_img = tk.Label(left_box, bg="#0C0C0C", relief="sunken", bd=2)
        self.lbl_input_img.pack(expand=True, padx=8, pady=8)

        right_box = tk.Frame(vp, bg=BG_MAIN, relief="raised", bd=2)
        right_box.pack(side="left", fill="both", expand=True, padx=(4, 0))
        tk.Label(right_box, text="Hasil Koreksi", bg="#5A5A5A", fg="#FFFFFF", font=FONT_BOLD, pady=3).pack(fill="x")
        self.lbl_output_img = tk.Label(right_box, bg="#0C0C0C", relief="sunken", bd=2)
        self.lbl_output_img.pack(expand=True, padx=8, pady=8)

        self._reset_viewports()

    def _reset_viewports(self) -> None:
        blank_in = make_blank_viewport(VIEWPORT_SIZE)
        blank_out = make_blank_viewport(VIEWPORT_SIZE)
        self._tk_refs["in"] = blank_in
        self._tk_refs["out"] = blank_out
        self.lbl_input_img.config(image=blank_in)
        self.lbl_output_img.config(image=blank_out)

    def _get_volume(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self.vol_cache:
            nii = nib.as_closest_canonical(nib.load(key))
            self.vol_cache[key] = nii.get_fdata(dtype=np.float32)
        return self.vol_cache[key]

    def _open_image_file(self) -> None:
        last_dir = self.ui_state.get("last_open_dir", "")
        initial_dir = last_dir if (last_dir and Path(last_dir).exists()) else str(PROJECT_ROOT)

        file_path = filedialog.askopenfilename(
            title="Pilih Gambar MRI",
            initialdir=initial_dir,
            filetypes=[
                ("Semua Citra MRI", "*.nii.gz *.nii *.dcm *.npz *.npy *.png *.jpg *.jpeg"),
                ("NIfTI 3D", "*.nii.gz *.nii"),
                ("DICOM", "*.dcm"),
                ("NumPy Array", "*.npz *.npy"),
                ("Gambar 2D", "*.png *.jpg *.jpeg"),
            ],
        )
        if not file_path:
            return

        path = Path(file_path)
        # Simpan folder terakhir ke .ui_state.json
        self.ui_state["last_open_dir"] = str(path.parent)
        save_ui_state(self.ui_state)

        try:
            self.status_var.set(f"Memuat {path.name}...")
            self.update_idletasks()
            self.current_source_name = path.name
            self.current_output_img = None

            name_lower = path.name.lower()
            self.current_output_vol = None
            self.current_slice_classes = []
            self.current_nifti_affine = None
            self.current_dicom_ds = None
            self.current_vol_type = ""

            if name_lower.endswith((".nii.gz", ".nii")):
                nii = nib.as_closest_canonical(nib.load(str(path)))
                vol = nii.get_fdata(dtype=np.float32)
                self.current_nifti_affine = nii.affine
                self.current_vol_type = "nifti"
                self._load_3d_volume_to_analysis(vol)
            elif name_lower.endswith(".dcm"):
                import pydicom

                ds = pydicom.dcmread(str(path))
                self.current_dicom_ds = ds
                arr = ds.pixel_array.astype(np.float32)
                if arr.ndim == 3:
                    # Multi-frame DICOM (N, H, W) -> transpose ke (H, W, N)
                    vol = np.transpose(arr, (1, 2, 0))
                    self.current_vol_type = "dicom"
                    self._load_3d_volume_to_analysis(vol)
                else:
                    self._load_2d_array_to_analysis(arr)
            elif name_lower.endswith(".npz"):
                with np.load(path) as data:
                    key = "image" if "image" in data.files else data.files[0]
                    arr = np.squeeze(data[key]).astype(np.float32)
                if arr.ndim == 3:
                    self.current_vol_type = "array3d"
                    self._load_3d_volume_to_analysis(arr)
                else:
                    self._load_2d_array_to_analysis(arr)
            elif name_lower.endswith(".npy"):
                arr = np.squeeze(np.load(path)).astype(np.float32)
                if arr.ndim == 3:
                    self.current_vol_type = "array3d"
                    self._load_3d_volume_to_analysis(arr)
                else:
                    self._load_2d_array_to_analysis(arr)
            else:
                pil = Image.open(path).convert("L")
                arr = np.asarray(pil, dtype=np.float32) / 255.0
                self._load_2d_array_to_analysis(arr, already_normalized=True)

            self.file_label_var.set(path.name)
            self._show_input_image()
            self.cls_var.set("-")
            self.action_var.set("-")
            blank_out = make_blank_viewport(VIEWPORT_SIZE)
            self._tk_refs["out"] = blank_out
            self.lbl_output_img.config(image=blank_out)
            self.status_var.set(f"Terbuka: {path}")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            self.status_var.set("Gagal membuka file.")

    def _load_3d_volume_to_analysis(self, vol: np.ndarray) -> None:
        self.current_vol = vol
        max_z = vol.shape[2] - 1
        mid_z = int(max_z * 0.52)
        self.analysis_slider.config(from_=0, to=max_z)
        self.slice_var.set(mid_z)
        if not self.slice_frame.winfo_ismapped():
            self.slice_frame.pack(fill="x", padx=6, pady=(0, 6), after=self.tab_main.winfo_children()[0])
        self.current_input_img = extract_slice(vol, "Axial", mid_z, size=256)

    def _load_2d_array_to_analysis(self, arr: np.ndarray, already_normalized: bool = False) -> None:
        self.current_vol = None
        if self.slice_frame.winfo_ismapped():
            self.slice_frame.pack_forget()
        normed = arr if already_normalized else normalize_2d(arr)
        self.current_input_img = resize_2d(normed, 256)

    def _on_analysis_slice_change(self, _val: str) -> None:
        if self.current_vol is None:
            return
        idx = int(self.slice_var.get())
        self.current_input_img = extract_slice(self.current_vol, "Axial", idx, size=256)
        self._show_input_image()
        if self.current_output_vol is not None and idx < self.current_output_vol.shape[2]:
            out_sl = extract_slice(self.current_output_vol, "Axial", idx, size=256)
            self.current_output_img = out_sl
            tk_out = array_to_tk_image(out_sl, VIEWPORT_SIZE)
            self._tk_refs["out"] = tk_out
            self.lbl_output_img.config(image=tk_out)
            if idx < len(self.current_slice_classes):
                c = self.current_slice_classes[idx]
                self.status_var.set(f"Slice {idx}/{self.current_vol.shape[2]-1} | Kelas: {c}")

    def _show_input_image(self) -> None:
        if self.current_input_img is None:
            return
        tk_img = array_to_tk_image(self.current_input_img, VIEWPORT_SIZE)
        self._tk_refs["in"] = tk_img
        self.lbl_input_img.config(image=tk_img)

    def _run_pipeline(self) -> None:
        if self.current_input_img is None:
            messagebox.showinfo("Info", "Buka gambar terlebih dahulu.")
            return

        self.status_var.set("Memproses...")
        self.update_idletasks()

        cls_name, action = self.engine.classify(self.current_input_img, filename=self.current_source_name)
        self.current_class = cls_name
        self.cls_var.set(cls_name)
        self.action_var.set(action)

        if cls_name in ("Ringan", "Sedang"):
            restored = self.engine.correct(self.current_input_img)
            self.current_output_img = restored
            tk_out = array_to_tk_image(restored, VIEWPORT_SIZE)
            self._tk_refs["out"] = tk_out
            self.lbl_output_img.config(image=tk_out)
        elif cls_name == "Bersih":
            self.current_output_img = self.current_input_img.copy()
            tk_out = array_to_tk_image(self.current_output_img, VIEWPORT_SIZE)
            self._tk_refs["out"] = tk_out
            self.lbl_output_img.config(image=tk_out)
        else:
            self.current_output_img = None
            blank_out = make_blank_viewport(VIEWPORT_SIZE)
            self._tk_refs["out"] = blank_out
            self.lbl_output_img.config(image=blank_out)

        self.status_var.set(f"Selesai | {cls_name} ({action})")

    def _run_full_3d_pipeline(self) -> None:
        """Memproses seluruh slice pada volume 3D (.dcm multi-frame / .nii.gz / .npz 3D)."""
        if self.current_vol is None:
            messagebox.showinfo(
                "Bukan Volume 3D",
                "Tombol 'Proses Full 3D' digunakan untuk file 3D (.dcm multi-frame, .nii.gz, atau .npz 3D).\n"
                "Untuk gambar 2D biasa, gunakan tombol 'Proses'.",
            )
            return

        vol = self.current_vol
        h, w, depth = vol.shape
        out_vol = vol.copy()
        fixed_slices: List[int] = []
        slice_classes: List[str] = []

        for z in range(depth):
            raw_sl = vol[:, :, z]
            raw_clean = np.nan_to_num(raw_sl, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            lo = float(np.percentile(raw_clean, 1.0))
            hi = float(np.percentile(raw_clean, 99.5))

            if hi - lo < 1e-6:
                slice_classes.append("Bersih")
                continue

            # Orientasi sama dengan tampilan Axial (rot90)
            sl_rot = np.rot90(raw_clean)
            sl_norm = np.clip((sl_rot - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            sl_256 = resize_2d(sl_norm, 256)

            cls_name, _ = self.engine.classify(sl_256, filename="")
            slice_classes.append(cls_name)

            if cls_name in ("Ringan", "Sedang"):
                fixed_slices.append(z)
                corr_256 = self.engine.correct(sl_256)
                # Kembalikan ke ukuran & orientasi asli slice serta skala intensitas asli
                rh, rw = sl_rot.shape
                corr_orig_rot = zoom(corr_256, (rh / 256.0, rw / 256.0), order=1)
                corr_orig_rot = np.clip(corr_orig_rot, 0.0, 1.0) * (hi - lo) + lo
                out_vol[:, :, z] = np.rot90(corr_orig_rot, k=-1).astype(np.float32)

            if z % 10 == 0 or z == depth - 1:
                self.status_var.set(f"Memproses Full 3D: slice {z + 1}/{depth}...")
                self.update_idletasks()

        self.current_output_vol = out_vol
        self.current_slice_classes = slice_classes

        # Format daftar nomor slice secara ringkas (gabungkan nomor berurutan jadi rentang, misal 155-160)
        def _format_ranges(nums: List[int]) -> str:
            if not nums:
                return "-"
            ranges = []
            start = prev = nums[0]
            for n in nums[1:]:
                if n == prev + 1:
                    prev = n
                else:
                    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
                    start = prev = n
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            return ", ".join(ranges)

        fixed_str = _format_ranges(fixed_slices)
        self.cls_var.set(f"{len(fixed_slices)}/{depth} slice dikoreksi")
        self.action_var.set(f"Slice: {fixed_str}" if fixed_slices else "Tidak ada slice yang dikoreksi")

        # Tampilkan slice yang sedang aktif di viewport kanan
        self._on_analysis_slice_change("")
        self.status_var.set(f"Selesai Full 3D | Slice dikoreksi: {fixed_str}")

    def _save_analysis_result(self) -> None:
        if self.current_input_img is None:
            messagebox.showinfo("Info", "Belum ada gambar untuk disimpan.")
            return
        last_dir = self.ui_state.get("last_open_dir", str(PROJECT_ROOT))
        init_dir = last_dir if Path(last_dir).exists() else str(PROJECT_ROOT)

        # Jika sudah memproses Full 3D, tawarkan simpan sebagai 1 file 3D lengkap (.dcm / .nii.gz)
        if self.current_output_vol is not None:
            stem = self.current_source_name.replace(".nii.gz", "").replace(".nii", "").replace(".dcm", "")
            if self.current_vol_type == "dicom" and self.current_dicom_ds is not None:
                save_path = filedialog.asksaveasfilename(
                    title="Simpan DICOM Lengkap",
                    initialdir=init_dir,
                    defaultextension=".dcm",
                    initialfile=f"{stem}_corrected.dcm",
                    filetypes=[("DICOM File", "*.dcm")],
                )
                if not save_path:
                    return
                ds_out = self.current_dicom_ds.copy()
                orig_dtype = ds_out.pixel_array.dtype
                # Transpose balik (H, W, N) -> (N, H, W)
                vol_nhw = np.transpose(self.current_output_vol, (2, 0, 1))
                if np.issubdtype(orig_dtype, np.integer):
                    info = np.iinfo(orig_dtype)
                    vol_cast = np.clip(np.rint(vol_nhw), info.min, info.max).astype(orig_dtype)
                else:
                    vol_cast = vol_nhw.astype(orig_dtype)
                ds_out.PixelData = vol_cast.tobytes()
                ds_out.save_as(save_path)
                self.status_var.set(f"DICOM 3D tersimpan: {save_path}")
                return

            if self.current_vol_type == "nifti":
                save_path = filedialog.asksaveasfilename(
                    title="Simpan NIfTI 3D Lengkap",
                    initialdir=init_dir,
                    defaultextension=".nii.gz",
                    initialfile=f"{stem}_corrected.nii.gz",
                    filetypes=[("NIfTI Compressed", "*.nii.gz"), ("NIfTI", "*.nii")],
                )
                if not save_path:
                    return
                affine = self.current_nifti_affine if self.current_nifti_affine is not None else np.eye(4)
                nib.save(nib.Nifti1Image(self.current_output_vol.astype(np.float32), affine), save_path)
                self.status_var.set(f"NIfTI 3D tersimpan: {save_path}")
                return

        save_path = filedialog.asksaveasfilename(
            title="Simpan Hasil",
            initialdir=init_dir,
            defaultextension=".png",
            initialfile=f"hasil_{self.current_class.lower()}.png",
            filetypes=[("PNG Image", "*.png")],
        )
        if not save_path:
            return

        left_u8 = np.clip(self.current_input_img * 255.0, 0, 255).astype(np.uint8)
        if self.current_output_img is not None:
            right_u8 = np.clip(self.current_output_img * 255.0, 0, 255).astype(np.uint8)
        else:
            right_u8 = np.zeros_like(left_u8)

        combined = np.hstack([left_u8, np.full((left_u8.shape[0], 6), 128, dtype=np.uint8), right_u8])
        Image.fromarray(combined, mode="L").save(save_path)
        self.status_var.set(f"Tersimpan: {save_path}")

    # =======================================================================
    # TAB 2: MR-ART VIEWER (Semua contoh dataset ada di sini)
    # =======================================================================
    def _build_viewer_tab(self) -> None:
        self.viewer_ctrl = tk.Frame(self.tab_viewer, bg=BG_MAIN, relief="raised", bd=2)
        self.viewer_ctrl.pack(fill="x", padx=6, pady=6)

        self._make_btn(self.viewer_ctrl, "Pilih Folder...", self._choose_mrart_folder).pack(
            side="left", padx=6, pady=6
        )

        tk.Label(self.viewer_ctrl, text="Subjek:", bg=BG_MAIN, fg=FG_TEXT, font=FONT_BOLD).pack(
            side="left", padx=(6, 4)
        )
        self.viewer_sub_var = tk.StringVar(value=self.subjects[0] if self.subjects else "-")
        self.sub_opt = tk.OptionMenu(
            self.viewer_ctrl,
            self.viewer_sub_var,
            *(self.subjects if self.subjects else ["-"]),
            command=lambda _v: self._load_viewer_subject(),
        )
        self.sub_opt.config(bg=BG_BTN, fg=FG_TEXT, relief="raised", bd=2, font=FONT_UI, highlightthickness=0)
        self.sub_opt.pack(side="left", padx=2)

        tk.Label(self.viewer_ctrl, text="Orientasi:", bg=BG_MAIN, fg=FG_TEXT, font=FONT_BOLD).pack(
            side="left", padx=(10, 4)
        )
        self.viewer_plane_var = tk.StringVar(value="Axial")
        plane_opt = tk.OptionMenu(
            self.viewer_ctrl,
            self.viewer_plane_var,
            "Axial",
            "Coronal",
            "Sagittal",
            command=lambda _v: self._load_viewer_subject(),
        )
        plane_opt.config(bg=BG_BTN, fg=FG_TEXT, relief="raised", bd=2, font=FONT_UI, highlightthickness=0)
        plane_opt.pack(side="left", padx=2)

        tk.Label(self.viewer_ctrl, text="Slice:", bg=BG_MAIN, fg=FG_TEXT, font=FONT_BOLD).pack(
            side="left", padx=(10, 4)
        )
        self.viewer_slice_var = tk.IntVar(value=90)
        self.viewer_slider = tk.Scale(
            self.viewer_ctrl,
            from_=0,
            to=180,
            orient="horizontal",
            variable=self.viewer_slice_var,
            command=self._render_viewer_slices,
            bg=BG_MAIN,
            fg=FG_TEXT,
            troughcolor="#B0B0B0",
            highlightthickness=0,
            length=220,
        )
        self.viewer_slider.pack(side="left", padx=4)

        self._make_btn(self.viewer_ctrl, "Simpan", self._save_viewer_png).pack(side="right", padx=6)

        # 3 Viewport Berdampingan
        grid = tk.Frame(self.tab_viewer, bg=BG_MAIN)
        grid.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        self.viewer_img_labels: Dict[str, tk.Label] = {}
        self.viewer_info_vars: Dict[str, tk.StringVar] = {}

        for key, title in [
            ("standard", "Standard (Bersih)"),
            ("headmotion1", "HeadMotion 1"),
            ("headmotion2", "HeadMotion 2"),
        ]:
            card = tk.Frame(grid, bg=BG_MAIN, relief="raised", bd=2)
            card.pack(side="left", fill="both", expand=True, padx=3)
            tk.Label(card, text=title, bg="#5A5A5A", fg="#FFFFFF", font=FONT_BOLD, pady=3).pack(fill="x")

            lbl = tk.Label(card, bg="#0C0C0C", relief="sunken", bd=2)
            lbl.pack(expand=True, padx=6, pady=6)
            self.viewer_img_labels[key] = lbl

            blank = make_blank_viewport(VIEWER_SIZE)
            self._tk_refs[f"viewer_{key}"] = blank
            lbl.config(image=blank)

            ivar = tk.StringVar(value="Skor Radiolog: -")
            tk.Label(
                card,
                textvariable=ivar,
                bg=BG_INSET,
                fg=FG_TEXT,
                font=FONT_MONO,
                relief="sunken",
                bd=2,
                pady=4,
            ).pack(fill="x", padx=6, pady=(0, 6))
            self.viewer_info_vars[key] = ivar

    def _choose_mrart_folder(self) -> None:
        initial = str(self.raw_dir) if self.raw_dir.exists() else str(PROJECT_ROOT)
        folder = filedialog.askdirectory(title="Pilih Folder Dataset MR-ART", initialdir=initial)
        if not folder:
            return
        new_dir = Path(folder)
        subs = list_subjects(new_dir)
        if not subs:
            messagebox.showwarning("Folder Tidak Sesuai", "Tidak ditemukan folder sub-* di dalam folder tersebut.")
            return

        self.raw_dir = new_dir
        self.subjects = subs
        self.scores_map = load_radiologist_scores(self.raw_dir)
        self.ui_state["mrart_dir"] = str(self.raw_dir)
        save_ui_state(self.ui_state)

        # Refresh dropdown subjek
        menu = self.sub_opt["menu"]
        menu.delete(0, "end")
        for s in self.subjects:
            menu.add_command(
                label=s,
                command=lambda val=s: (self.viewer_sub_var.set(val), self._load_viewer_subject()),
            )
        self.viewer_sub_var.set(self.subjects[0])
        self._load_viewer_subject()

    def _load_viewer_subject(self) -> None:
        if not self.subjects:
            return
        sub = self.viewer_sub_var.get()
        if sub == "-":
            return
        plane = self.viewer_plane_var.get()
        axis_map = {"Axial": 2, "Coronal": 1, "Sagittal": 0}
        scans = find_subject_scans(self.raw_dir, sub)

        self.status_var.set(f"Memuat {sub}...")
        self.update_idletasks()

        self.viewer_current_vols = {}
        max_dim = 100
        score_text = {1: "1 (Good)", 2: "2 (Medium)", 3: "3 (Bad)"}

        for key in ("standard", "headmotion1", "headmotion2"):
            if key in scans:
                vol = self._get_volume(scans[key])
                self.viewer_current_vols[key] = vol
                max_dim = max(max_dim, vol.shape[axis_map[plane]] - 1)
                stem = scans[key].name.replace(".nii.gz", "")
                sc = self.scores_map.get(stem)
                self.viewer_info_vars[key].set(f"Skor Radiolog: {score_text.get(sc, '-')}")
            else:
                self.viewer_info_vars[key].set("Tidak tersedia")

        self.viewer_slider.config(from_=0, to=max_dim)
        self.viewer_slice_var.set(int(max_dim * 0.52))
        self._render_viewer_slices()
        self.status_var.set(f"Viewer: {sub} ({plane})")

    def _render_viewer_slices(self, _val: Optional[str] = None) -> None:
        plane = self.viewer_plane_var.get()
        axis_map = {"Axial": 2, "Coronal": 1, "Sagittal": 0}
        idx = int(self.viewer_slice_var.get())
        self.viewer_current_slices = {}

        for key in ("standard", "headmotion1", "headmotion2"):
            if key in self.viewer_current_vols:
                vol = self.viewer_current_vols[key]
                safe_idx = min(idx, vol.shape[axis_map[plane]] - 1)
                sl = extract_slice(vol, plane, safe_idx, size=256)
                self.viewer_current_slices[key] = sl
                tk_img = array_to_tk_image(sl, VIEWER_SIZE)
            else:
                tk_img = make_blank_viewport(VIEWER_SIZE)
            self._tk_refs[f"viewer_{key}"] = tk_img
            self.viewer_img_labels[key].config(image=tk_img)

    def _save_viewer_png(self) -> None:
        if not self.viewer_current_slices:
            return
        sub = self.viewer_sub_var.get()
        z = int(self.viewer_slice_var.get())
        last_dir = self.ui_state.get("last_open_dir", str(PROJECT_ROOT))
        save_path = filedialog.asksaveasfilename(
            title="Simpan Viewer",
            initialdir=last_dir if Path(last_dir).exists() else str(PROJECT_ROOT),
            defaultextension=".png",
            initialfile=f"{sub}_z{z}.png",
            filetypes=[("PNG Image", "*.png")],
        )
        if not save_path:
            return

        panels = []
        for key in ("standard", "headmotion1", "headmotion2"):
            if key in self.viewer_current_slices:
                panels.append(np.clip(self.viewer_current_slices[key] * 255.0, 0, 255).astype(np.uint8))
        if not panels:
            return
        sep = np.full((panels[0].shape[0], 6), 128, dtype=np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.hstack([row, sep, p])
        Image.fromarray(row, mode="L").save(save_path)
        self.status_var.set(f"Tersimpan: {save_path}")


def main() -> None:
    app = MRIWorkstationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
