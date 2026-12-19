"""Fetch the LGG MRI Segmentation dataset, or build the offline synthetic fallback.

Usage
-----
    python scripts/download_data.py                 # try Kaggle, fall back to synthetic
    python scripts/download_data.py --source kaggle # Kaggle only (fails loudly)
    python scripts/download_data.py --source synthetic
    python scripts/download_data.py --zip path/to/archive.zip   # manual download

Dataset: "Brain MRI segmentation" by Mateusz Buda (Kaggle: mateuszbuda/lgg-mri-segmentation),
derived from TCGA-LGG / TCIA with expert FLAIR abnormality masks. See docs/DATASET.md for the
license (CC BY-NC-SA 4.0) and required citations.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from neuroseg.data.lgg import build_index, find_lgg_root  # noqa: E402
from neuroseg.data.synthetic import generate_synthetic_dataset  # noqa: E402
from neuroseg.paths import LGG_RAW_DIR, SYNTHETIC_DIR  # noqa: E402

KAGGLE_HANDLE = "mateuszbuda/lgg-mri-segmentation"


def _install_tree(src_root: Path) -> Path:
    src = find_lgg_root(src_root)
    dst = LGG_RAW_DIR / "kaggle_3m"
    if dst.exists():
        print(f"[data] {dst} already exists — leaving it untouched")
        return dst
    print(f"[data] copying {src} -> {dst}")
    shutil.copytree(src, dst)
    return dst


def from_kaggle() -> Path:
    try:
        import kagglehub
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("kagglehub is not installed: pip install kagglehub") from e
    print(f"[data] downloading {KAGGLE_HANDLE} via kagglehub ...")
    path = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    return _install_tree(path)


def from_zip(zip_path: Path) -> Path:
    extract_to = LGG_RAW_DIR / "_extract"
    print(f"[data] extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_to)
    dst = _install_tree(extract_to)
    shutil.rmtree(extract_to, ignore_errors=True)
    return dst


def synthetic(n_patients: int, seed: int) -> Path:
    print(f"[data] generating synthetic LGG-like data ({n_patients} patients) ...")
    return generate_synthetic_dataset(SYNTHETIC_DIR, n_patients=n_patients, seed=seed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", choices=["auto", "kaggle", "synthetic"], default="auto")
    ap.add_argument("--zip", type=Path, help="Use a manually downloaded Kaggle archive")
    ap.add_argument("--synthetic-patients", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.zip:
        root = from_zip(args.zip)
    elif args.source == "synthetic":
        root = synthetic(args.synthetic_patients, args.seed)
    elif args.source == "kaggle":
        root = from_kaggle()
    else:
        try:
            root = from_kaggle()
        except Exception as e:  # network / auth / offline
            print(f"[data] Kaggle download failed ({type(e).__name__}: {e}).")
            print("[data] Falling back to the synthetic dataset (NOT real MRI).")
            root = synthetic(args.synthetic_patients, args.seed)

    df = build_index(root, cache=True)
    print(
        f"[data] ready: {root}\n"
        f"       patients={df['patient_id'].nunique()} cases={df['case_id'].nunique()} "
        f"slices={len(df)} tumor_slices={int(df['has_tumor'].sum())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
