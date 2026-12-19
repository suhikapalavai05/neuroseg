"""Generate the frontend's static data from the committed reports (no metrics are typed by hand).

    python scripts/build_web_data.py

Writes frontend/src/data/{results,hero}.json and frontend/public/{figures,hero}/*.
The hero contours come from running the exported ResNet34 ONNX model on demo case-01.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
WEB = ROOT / "frontend"
DATA = WEB / "src" / "data"
PUBLIC = WEB / "public"
MODELS = ("unet_scratch", "unet_resnet34")


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v: str) -> float | None:
    try:
        x = float(v)
    except ValueError:
        return None
    return None if x != x else round(x, 4)  # NaN → None


def results() -> dict:
    cmp = json.loads((REPORTS / "comparison.json").read_text())
    out: dict = {"comparison": cmp["paired_b_minus_a"], "models": {}}
    for name in MODELS:
        d = REPORTS / name
        metrics = json.loads((d / "metrics_test.json").read_text())
        tta = json.loads((d / "metrics_test_tta.json").read_text())
        out["models"][name] = {
            "metrics": metrics["metrics"],
            "meta": {k: v for k, v in metrics.items() if k not in ("metrics",)},
            "tta": tta["metrics"],
            "uncertainty": json.loads((d / "uncertainty_test.json").read_text()),
            "error_analysis": {
                k: v
                for k, v in json.loads((d / "error_analysis.json").read_text()).items()
                if k != "worst_slices"
            },
            "per_patient": [
                {
                    "patient": r["patient_id"].replace("TCGA_", ""),
                    "dice": num(r["dice"]),
                    "tumor_slices": int(r["tumor_slices"]),
                    "recall": num(r["recall"]),
                }  # fmt: skip
                for r in read_csv(d / "per_patient_test.csv")
            ],
            "history": [{k: num(v) for k, v in r.items()} for r in read_csv(d / "history.csv")],
        }
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text())
    for name in MODELS:
        m = manifest["models"][name]
        out["models"][name]["serving"] = {
            "params": m["params"], "img_size": m["img_size"], "parity": m["parity"],
            "checkpoint_epoch": m["checkpoint_epoch"], "recipe": m["recipe"],
            "onnx_mb": m["files"]["onnx"]["mb"],
        }  # fmt: skip
    return out


def contour_path(mask: np.ndarray) -> str:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in cs:
        if cv2.contourArea(c) < 4:
            continue
        c = cv2.approxPolyDP(c, 0.6, True)[:, 0, :]
        pts = " L".join(f"{x + 0.5:.1f} {y + 0.5:.1f}" for x, y in c)
        parts.append(f"M{pts} Z")
    return " ".join(parts)


def hero() -> dict:
    sys.path.insert(0, str(ROOT / "backend"))
    from neuroseg_api.demo import demo_image, demo_mask, dice
    from neuroseg_api.engine import Engine

    img, ref = demo_image("case-01"), demo_mask("case-01")
    assert img is not None and ref is not None
    eng = Engine(ROOT / "models", threads=2, gradcam_enabled=False)
    res = eng.segment(img, "unet_resnet34", uncertainty=False, explain=False)
    import base64

    raw = base64.b64decode(res["layers"]["mask"].split(",", 1)[1])
    pred = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE) > 127
    (PUBLIC / "hero").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PUBLIC / "hero" / "slice.webp"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_WEBP_QUALITY, 92])  # fmt: skip
    return {
        "size": img.shape[0],
        "expert": contour_path(ref),
        "model": contour_path(pred),
        "dice": round(dice(pred, ref), 3),
        "case": "case-01",
    }


def figures() -> None:
    out = PUBLIC / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for src, name in [
        (REPORTS / "unet_resnet34" / "worst20.png", "worst20_resnet34.webp"),
        (REPORTS / "explain" / "unet_resnet34_uncertainty_gradcam.png", "explain_resnet34.webp"),
        (REPORTS / "explain" / "unet_scratch_uncertainty_gradcam.png", "explain_scratch.webp"),
    ]:
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out / name), im, [cv2.IMWRITE_WEBP_QUALITY, 80])


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "results.json").write_text(json.dumps(results(), indent=1) + "\n")
    h = hero()
    (DATA / "hero.json").write_text(json.dumps(h, indent=1) + "\n")
    figures()
    print("hero dice", h["dice"], "| wrote", DATA, "and", PUBLIC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
