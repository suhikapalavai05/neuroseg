"""Generate the README's animated assets from real data.

Writes to docs/assets/:
  banner-{light,dark}.svg    self-drawing brain outline + scan line (pure SVG/CSS)
  tagline-{light,dark}.svg   typing tagline (pure SVG/CSS)
  before-after.gif           wipe from raw slice to expert vs model outlines, 4 test cases

The brain and tumor outlines are traced from a held-out test slice (demo case-01), and the
model outline and every Dice value come from running the exported ONNX model on it. Nothing is
drawn by hand. Needs `models/` (python -m neuroseg.export) and the backend package on the path.

    python scripts/make_readme_assets.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from neuroseg_api.demo import demo_image, demo_mask, demo_meta, dice  # noqa: E402
from neuroseg_api.engine import Engine  # noqa: E402
from neuroseg_api.imaging import preprocess, to_native  # noqa: E402

OUT = ROOT / "docs" / "assets"
MODEL = "unet_resnet34"

# design tokens (frontend/tailwind.config.ts)
FILM, INK, GRAPHITE = "#E8EDF1", "#15212C", "#53626F"
LIGHTBOX, LIGHTBOX_RAISED, LIGHTBOX_RULE, LIGHTBOX_TEXT = "#0E1A24", "#172633", "#2A3B4A", "#D5DFE7"
EXPERT, MODEL_ROSE, COBALT = "#2FBF84", "#E5426F", "#2347C6"
GH_DARK_BG = "#0D1117"


@dataclass
class Case:
    id: str
    title: str
    image: np.ndarray  # RGB uint8
    expert: np.ndarray  # bool
    pred: np.ndarray  # bool
    dice: float


def predict(engine: Engine, image: np.ndarray) -> np.ndarray:
    m = engine.get(MODEL)
    x = preprocess(image, m.size)[None]
    prob = 1 / (1 + np.exp(-m.logits(x)[0]))
    return to_native(prob, image.shape[:2]) > m.threshold


def load_cases(engine: Engine, ids: list[str]) -> list[Case]:
    titles = {c["id"]: c["title"] for c in demo_meta()["cases"]}
    out = []
    for cid in ids:
        img, ref = demo_image(cid), demo_mask(cid)
        assert img is not None and ref is not None, cid
        pred = predict(engine, img)
        out.append(Case(cid, titles[cid], img, ref, pred, dice(pred, ref)))
    return out


# ---- SVG helpers ---------------------------------------------------------------------------
def contour_path(mask: np.ndarray, scale: float, dx: float, dy: float, eps: float = 0.8) -> str:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < 12:
            continue
        c = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(float)
        pts = [f"{dx + x * scale:.1f} {dy + y * scale:.1f}" for x, y in c]
        parts.append("M" + " L".join(pts) + "Z")
    return " ".join(parts)


def head_mask(image: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(image.max(axis=2), (5, 5), 0)
    m = (g > 18).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == keep).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return m > 0


def inner_contours(image: np.ndarray, head: np.ndarray, scale: float, dx: float, dy: float) -> str:
    """A few iso-intensity lines inside the head (ventricles/sulci) so the slice reads as a brain."""
    flair = cv2.GaussianBlur(image[..., 1], (7, 7), 0)
    eroded = cv2.erode(head.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    inside = flair[eroded]
    lo = np.percentile(inside, 12)
    dark = (flair < lo) & eroded
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return contour_path(dark > 0, scale, dx, dy, eps=1.0)


def banner_svg(case: Case, dark: bool) -> str:
    bg = GH_DARK_BG if dark else FILM
    title = LIGHTBOX_TEXT if dark else INK
    sub = "#9AA9B6" if dark else GRAPHITE
    box_stroke = LIGHTBOX_RULE if dark else LIGHTBOX
    W, H = 1200, 300
    bx, by, bs = 872, 22, 256
    pad = 8
    scale = (bs - 2 * pad) / case.image.shape[1]
    ox, oy = bx + pad, by + pad
    head = head_mask(case.image)
    brain = contour_path(head, scale, ox, oy, eps=1.2)
    inner = inner_contours(case.image, head, scale, ox, oy)
    expert = contour_path(case.expert, scale, ox, oy)
    model = contour_path(case.pred, scale, ox, oy)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">
<title id="t">NeuroSeg</title>
<desc id="d">An outline of a brain MRI slice draws itself, then the expert tumor outline (green, wide) and the model outline (rose, thin) appear, while a scan line sweeps over the image. Outlines traced from a held-out test slice; the model scores Dice {case.dice:.2f} on it.</desc>
<style>
  .draw {{ fill: none; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 1; stroke-dashoffset: 0;
          animation: draw var(--d, 2.4s) cubic-bezier(.45,.05,.25,1) var(--t, 0s) both; }}
  @keyframes draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
  .fade {{ animation: fade .8s ease-out var(--t, 0s) both; }}
  @keyframes fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
  .scan {{ opacity: 0; animation: scan 5.5s cubic-bezier(.6,0,.4,1) 3.6s infinite; }}
  @keyframes scan {{ 0% {{ transform: translateY(0); opacity: 0; }} 8% {{ opacity: 1; }}
                    70% {{ transform: translateY({bs - 4}px); opacity: 1; }} 78%,100% {{ transform: translateY({bs - 4}px); opacity: 0; }} }}
  @media (prefers-reduced-motion: reduce) {{ .draw, .fade {{ animation: none; }} .scan {{ display: none; }} }}
  text {{ font-family: "Archivo", "Helvetica Neue", "Segoe UI", Arial, sans-serif; }}
</style>
<rect width="{W}" height="{H}" fill="{bg}"/>
<g>
  <text x="64" y="128" font-size="92" font-weight="800" letter-spacing="-3" fill="{title}">NeuroSeg</text>
  <text x="68" y="176" font-size="26" fill="{sub}">U-Net brain-tumor segmentation on MRI,</text>
  <text x="68" y="210" font-size="26" fill="{sub}">with the uncertainty and the failures left in.</text>
  <g class="fade" style="--t:2.6s" font-size="17" fill="{sub}">
    <line x1="70" y1="252" x2="102" y2="252" stroke="{EXPERT}" stroke-width="6" stroke-linecap="round"/>
    <text x="114" y="258">Expert outline</text>
    <line x1="262" y1="252" x2="294" y2="252" stroke="{MODEL_ROSE}" stroke-width="2.2" stroke-linecap="round"/>
    <text x="306" y="258">Model outline, Dice {case.dice:.2f} on this held-out slice</text>
  </g>
</g>
<defs><clipPath id="box"><rect x="{bx}" y="{by}" width="{bs}" height="{bs}" rx="6"/></clipPath>
  <linearGradient id="beam" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#7F9BFF" stop-opacity="0"/><stop offset=".85" stop-color="#7F9BFF" stop-opacity=".28"/>
    <stop offset="1" stop-color="#C9D6FF" stop-opacity=".9"/></linearGradient></defs>
<rect x="{bx}" y="{by}" width="{bs}" height="{bs}" rx="6" fill="{LIGHTBOX}" stroke="{box_stroke}"/>
<g clip-path="url(#box)">
  <path class="draw" pathLength="1" style="--d:2.6s" d="{brain}" stroke="{LIGHTBOX_TEXT}" stroke-opacity=".9" stroke-width="1.6"/>
  <path class="draw" pathLength="1" style="--t:.9s;--d:2.2s" d="{inner}" stroke="{LIGHTBOX_TEXT}" stroke-opacity=".38" stroke-width="1.1"/>
  <path class="draw" pathLength="1" style="--t:2.3s;--d:1.3s" d="{expert}" stroke="#04140D" stroke-opacity=".8" stroke-width="7"/>
  <path class="draw" pathLength="1" style="--t:2.3s;--d:1.3s" d="{expert}" stroke="{EXPERT}" stroke-width="4"/>
  <path class="draw" pathLength="1" style="--t:3.0s;--d:1.3s" d="{model}" stroke="{MODEL_ROSE}" stroke-width="1.6"/>
  <g class="scan"><rect x="{bx}" y="{by - 40}" width="{bs}" height="44" fill="url(#beam)"/></g>
</g>
</svg>
"""


def tagline_svg(lines: list[str], dark: bool) -> str:
    fg = LIGHTBOX_TEXT if dark else INK
    accent = "#7F9BFF" if dark else COBALT
    fs, cw = 20, 12.04  # DejaVu Sans Mono / most monospace faces: 0.6 em advance
    W, H = 760, 40
    slot, n = 5.0, len(lines)
    T = slot * n
    css, body = [], []
    for i, line in enumerate(lines):
        w = len(line) * cw + 2
        s = i * slot
        a, b, c, d = s, s + 2.2, s + 4.3, s + 4.7  # type, hold, erase, gone
        pct = [100 * v / T for v in (a, b, c, d)]
        css.append(
            f"@keyframes l{i} {{ 0%{{width:0}} {pct[0]:.3f}%{{width:0;animation-timing-function:steps({len(line)},end)}}"
            f" {pct[1]:.3f}%{{width:{w:.1f}px}} {pct[2]:.3f}%{{width:{w:.1f}px;animation-timing-function:ease-in}}"
            f" {pct[3]:.3f}%{{width:0}} 100%{{width:0}} }}"
        )
        css.append(
            f"@keyframes c{i} {{ 0%{{transform:translateX(0);opacity:0}}"
            f" {max(pct[0] - 0.01, 0):.3f}%{{transform:translateX(0);opacity:0}}"
            f" {pct[0]:.3f}%{{transform:translateX(0);opacity:1;animation-timing-function:steps({len(line)},end)}}"
            f" {pct[1]:.3f}%{{transform:translateX({w:.1f}px);opacity:1}} {pct[2]:.3f}%{{transform:translateX({w:.1f}px);opacity:1;animation-timing-function:ease-in}}"
            f" {pct[3]:.3f}%{{transform:translateX(0);opacity:0}} 100%{{opacity:0}} }}"
        )
        css.append(f"#r{i}{{animation:l{i} {T}s infinite}} #k{i}{{animation:c{i} {T}s infinite}}")
        body.append(
            f'<clipPath id="p{i}"><rect id="r{i}" x="18" y="4" width="0" height="32"/></clipPath>'
            f'<text x="20" y="27" textLength="{len(line) * cw:.1f}" lengthAdjust="spacing" clip-path="url(#p{i})">{line}</text>'
            f'<rect id="k{i}" class="caret" x="20" y="9" width="2" height="23" opacity="0"/>'
        )
    first_w = len(lines[0]) * cw + 2
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{" / ".join(lines)}">
<style>
  text {{ font-family: "DejaVu Sans Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace; font-size: {fs}px; fill: {fg}; }}
  .caret {{ fill: {accent}; }}
  .static {{ display: none; }}
  {" ".join(css)}
  @media (prefers-reduced-motion: reduce) {{ .anim {{ display: none; }} .static {{ display: inline; }} }}
</style>
<g class="anim">{"".join(body)}</g>
<g class="static"><text x="20" y="27" textLength="{len(lines[0]) * cw:.1f}" lengthAdjust="spacing">{lines[0]}</text><rect x="{20 + first_w:.1f}" y="9" width="2" height="23" fill="{accent}"/></g>
</svg>
"""


# ---- before/after GIF ----------------------------------------------------------------------
def hex_rgb(h: str) -> tuple[int, int, int]:
    return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))


def overlay(case: Case, size: int) -> tuple[np.ndarray, np.ndarray]:
    base = cv2.resize(case.image, (size, size), interpolation=cv2.INTER_CUBIC)
    after = base.copy()
    pred = cv2.resize(case.pred.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    ref = cv2.resize(case.expert.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    rose = np.array(hex_rgb(MODEL_ROSE), float)
    fill = pred > 0
    after[fill] = (after[fill] * 0.62 + rose * 0.38).astype(np.uint8)
    rc, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pc, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(after, rc, -1, (4, 20, 13), 8, cv2.LINE_AA)
    cv2.drawContours(after, rc, -1, hex_rgb(EXPERT), 4, cv2.LINE_AA)
    cv2.drawContours(after, pc, -1, hex_rgb(MODEL_ROSE), 2, cv2.LINE_AA)
    return base, after


def before_after_gif(cases: list[Case], path: Path) -> None:
    S, CAP = 480, 92
    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_title = ImageFont.truetype(str(fdir / "DejaVuSans-Bold.ttf"), 20)
    f_body = ImageFont.truetype(str(fdir / "DejaVuSans.ttf"), 15)
    frames: list[Image.Image] = []
    durations: list[int] = []

    def frame(img: np.ndarray, case: Case, x: int | None, show_result: bool) -> Image.Image:
        canvas = Image.new("RGB", (S, S + CAP), hex_rgb(LIGHTBOX))
        canvas.paste(Image.fromarray(img), (0, 0))
        d = ImageDraw.Draw(canvas)
        if x is not None:
            d.line([(x, 0), (x, S)], fill=(240, 244, 248), width=2)
        d.rectangle([0, S, S, S + CAP], fill=hex_rgb(LIGHTBOX_RAISED))
        d.text(
            (18, S + 14),
            f"{case.title} (held-out test slice)",
            font=f_title,
            fill=hex_rgb(LIGHTBOX_TEXT),
        )
        if show_result:
            verdict = "missed" if case.dice < 0.2 else f"Dice {case.dice:.2f} vs expert"
            d.line([(20, S + 62), (44, S + 62)], fill=hex_rgb(EXPERT), width=6)
            d.text((52, S + 53), "Expert", font=f_body, fill=hex_rgb(LIGHTBOX_TEXT))
            d.line([(120, S + 62), (144, S + 62)], fill=hex_rgb(MODEL_ROSE), width=2)
            d.text((152, S + 53), f"Model: {verdict}", font=f_body, fill=hex_rgb(LIGHTBOX_TEXT))
        else:
            d.text(
                (20, S + 53),
                "MRI slice (pre-contrast, FLAIR, post-contrast as RGB)",
                font=f_body,
                fill=(154, 169, 182),
            )
        return canvas

    for case in cases:
        before, after = overlay(case, S)
        frames.append(frame(before, case, None, False))
        durations.append(900)
        steps = 16
        for k in range(1, steps + 1):
            t = k / steps
            x = int(S * (1 - (1 - t) ** 3))
            img = before.copy()
            img[:, :x] = after[:, :x]
            frames.append(frame(img, case, x if k < steps else None, k == steps))
            durations.append(45 if k < steps else 2600)
    pal = [
        f.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for f in frames
    ]
    pal[0].save(
        path,
        save_all=True,
        append_images=pal[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.models_dir, threads=2, mc_samples=1, gradcam_enabled=False)
    cases = load_cases(engine, ["case-01", "case-02", "case-03", "case-04"])
    for c in cases:
        print(f"{c.id} {c.title:14s} dice={c.dice:.3f}")
    hero = cases[0]
    for dark in (False, True):
        tag = "dark" if dark else "light"
        (OUT / f"banner-{tag}.svg").write_text(banner_svg(hero, dark), encoding="utf-8")
        (OUT / f"tagline-{tag}.svg").write_text(
            tagline_svg(
                [
                    "U-Net segments low-grade glioma on brain MRI slices",
                    "Dice 0.738 ± 0.124 across 16 held-out patients",
                    "uncertainty maps, Grad-CAM, and the failures shown",
                    "a learning project, not a tool for medical decisions",
                ],
                dark,
            ),
            encoding="utf-8",
        )
    before_after_gif(cases, OUT / "before-after.gif")
    for p in sorted(OUT.iterdir()):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
