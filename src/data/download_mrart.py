"""Downloader langsung dataset MR-ART (OpenNeuro ds004173) via S3 HTTPS publik.

Tidak membutuhkan akun AWS, DataLad, atau autentikasi khusus.
Mendukung:
- Download sebagian subjek (--max-subjects) untuk uji cepat, atau seluruh 148 subjek.
- Resume otomatis (melewati file yang sudah terunduh dengan ukuran sama).
- Download paralel (--workers).

Contoh penggunaan:
    python src/data/download_mrart.py --max-subjects 30
    python src/data/download_mrart.py
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

S3_BUCKET_URL = "https://s3.amazonaws.com/openneuro.org"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SUBJECT_RE = re.compile(r"/(sub-[A-Za-z0-9]+)/")


def list_s3_objects(accession: str) -> List[Tuple[str, int]]:
    """Mengambil daftar semua (key, size_bytes) dari bucket publik OpenNeuro."""
    prefix = f"{accession}/"
    objects: List[Tuple[str, int]] = []
    continuation_token = None

    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if continuation_token:
            params["continuation-token"] = continuation_token
        url = f"{S3_BUCKET_URL}?{urllib.parse.urlencode(params)}"

        with urllib.request.urlopen(url, timeout=60) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        for content in root.findall("s3:Contents", S3_NS):
            key_el = content.find("s3:Key", S3_NS)
            size_el = content.find("s3:Size", S3_NS)
            if key_el is not None and size_el is not None:
                objects.append((key_el.text or "", int(size_el.text or "0")))

        is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_truncated.lower() == "true":
            continuation_token = root.findtext("s3:NextContinuationToken", namespaces=S3_NS)
        else:
            break

    return objects


def select_files(
    objects: List[Tuple[str, int]],
    accession: str,
    max_subjects: int | None = None,
    include_derivatives_scores: bool = True,
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Memilih metadata utama + file T1w MRI (.nii.gz & .json) sesuai batas subjek."""
    prefix = f"{accession}/"
    all_subjects = sorted(
        {
            m.group(1)
            for key, _ in objects
            if (m := SUBJECT_RE.search(key)) is not None and "/anat/" in key
        }
    )
    selected_subjects = all_subjects[:max_subjects] if max_subjects else all_subjects
    selected_set = set(selected_subjects)

    chosen: List[Tuple[str, int]] = []
    for key, size in objects:
        rel = key[len(prefix) :] if key.startswith(prefix) else key
        if not rel or rel.endswith("/"):
            continue

        # 1. File metadata di root (participants.tsv, dataset_description.json, dll.)
        if "/" not in rel and rel.endswith((".tsv", ".json", ".txt", ".md")):
            chosen.append((key, size))
            continue

        # 2. File skor neuroradiolog / kualitas di derivatives (biasanya scores.tsv / .csv / .json)
        if include_derivatives_scores and rel.startswith("derivatives/"):
            if rel.endswith((".tsv", ".csv", ".json")) and ("score" in rel.lower() or rel.count("/") <= 2):
                chosen.append((key, size))
                continue

        # 3. Scan MRI T1w untuk subjek terpilih (standard, headmotion1, headmotion2)
        m = SUBJECT_RE.search(key)
        if m and m.group(1) in selected_set and "/anat/" in key:
            if rel.endswith((".nii.gz", ".json")):
                chosen.append((key, size))

    return chosen, selected_subjects


def download_one(key: str, expected_size: int, accession: str, out_dir: Path) -> Tuple[str, str]:
    """Mengunduh satu file dari S3 dengan pengecekan resume."""
    prefix = f"{accession}/"
    rel = key[len(prefix) :] if key.startswith(prefix) else key
    dest = out_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size == expected_size and expected_size > 0:
        return rel, "skipped"

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    url = f"{S3_BUCKET_URL}/{urllib.parse.quote(key)}"

    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp_dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)

    tmp_dest.replace(dest)
    return rel, "downloaded"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MR-ART dataset (OpenNeuro ds004173)")
    parser.add_argument("--accession", type=str, default="ds004173", help="OpenNeuro accession ID")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Folder tujuan (default: data/raw/mrart dari root proyek)",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Batasi jumlah subjek (misal 30 untuk uji cepat; kosongkan untuk semua 148 subjek)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Jumlah thread download paralel")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hanya tampilkan jumlah file & total ukuran tanpa mengunduh",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    out_dir = Path(args.out_dir) if args.out_dir else project_root / "data" / "raw" / "mrart"

    print(f"[INFO] Mengambil daftar file OpenNeuro {args.accession}...")
    objects = list_s3_objects(args.accession)
    chosen, subjects = select_files(objects, args.accession, max_subjects=args.max_subjects)

    total_mb = sum(sz for _, sz in chosen) / (1024 * 1024)
    print(f"[INFO] Subjek dipilih : {len(subjects)} subjek")
    print(f"[INFO] Jumlah file    : {len(chosen)} file (~{total_mb:.1f} MB)")
    print(f"[INFO] Tujuan         : {out_dir}")

    if args.dry_run:
        print("[DRY-RUN] Selesai tanpa mengunduh file.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, key, sz, args.accession, out_dir): key for key, sz in chosen
        }
        total = len(futures)
        for idx, fut in enumerate(as_completed(futures), start=1):
            key = futures[fut]
            try:
                rel, status = fut.result()
                if status == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
                if idx % 10 == 0 or idx == total:
                    print(
                        f"  Progress: {idx}/{total} | baru={downloaded}, skip={skipped}, gagal={failed}"
                    )
            except Exception as exc:
                failed += 1
                print(f"  [ERROR] Gagal mengunduh {key}: {exc}", file=sys.stderr)

    print(f"[DONE] Selesai! Baru={downloaded}, Skip={skipped}, Gagal={failed}")


if __name__ == "__main__":
    main()
