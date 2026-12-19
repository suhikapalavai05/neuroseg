"""Create and save the patient-level split for a dataset root.

    python scripts/make_split.py --data-root raw/lgg --out ml/splits/lgg_split.json
    python scripts/make_split.py --data-root synthetic/lgg_like \
        --out ml/splits/synthetic_split.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from neuroseg.data.lgg import build_index  # noqa: E402
from neuroseg.data.split import make_patient_split, save_split  # noqa: E402
from neuroseg.paths import resolve, resolve_data  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="relative to $NEUROSEG_DATA_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="Overwrite an existing split file")
    args = ap.parse_args()

    out = resolve(args.out)
    if out.exists() and not args.force:
        print(f"[split] {out} exists; refusing to overwrite (pass --force). Splits are frozen.")
        return 1

    df = build_index(resolve_data(args.data_root))
    split = make_patient_split(df, args.val_frac, args.test_frac, args.seed)
    record = save_split(
        split,
        df,
        out,
        meta={
            "data_root": args.data_root,
            "seed": args.seed,
            "val_frac": args.val_frac,
            "test_frac": args.test_frac,
            "unit": "patient",
        },
    )
    print(f"[split] wrote {out} (fingerprint {record['fingerprint']})")
    for name, s in record["stats"].items():
        print(
            f"  {name:5s} patients={s['patients']:3d} slices={s['slices']:5d} "
            f"tumor_slices={s['tumor_slices']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
