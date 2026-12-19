"""Record the README demo: drive the running web app with Playwright and save a GIF.

Start the stack first (`docker compose up`, or `make api` + `make web`), then:

    pip install playwright pillow && python -m playwright install chromium
    python scripts/record_demo.py --base-url http://localhost:3000

Every frame is a real screenshot of the app talking to the real API and model: nothing is
mocked. Writes docs/assets/demo.gif (and demo.webm with --video).
"""

from __future__ import annotations

import argparse
import time
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIEW = (1440, 900)


class Recorder:
    def __init__(self, page: Page, width: int) -> None:
        self.page = page
        self.width = width
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []
        self._held: list[bool] = []
        self._last = time.perf_counter()

    def snap(self, n: int = 1, every: float = 0.12, hold_ms: int | None = None) -> None:
        """Take n screenshots `every` seconds apart. A frame lasts until the next one was taken
        (real time), unless it was given a fixed hold."""
        for i in range(n):
            png = self.page.screenshot(type="png")
            img = Image.open(BytesIO(png)).convert("RGB")
            h = round(img.height * self.width / img.width)
            img = img.resize((self.width, h), Image.Resampling.LANCZOS)
            now = time.perf_counter()
            if self.durations and not self._held[-1]:
                self.durations[-1] = max(40, int((now - self._last) * 1000))
            self._last = now
            self.frames.append(img)
            self.durations.append(int(every * 1000))
            self._held.append(False)
            if i < n - 1:
                time.sleep(every)
        if hold_ms:
            self.hold(hold_ms)

    def hold(self, ms: int) -> None:
        self.durations[-1] = ms
        self._held[-1] = True

    def save(self, path: Path, colors: int) -> None:
        pal = [
            f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            for f in self.frames
        ]
        pal[0].save(
            path,
            save_all=True,
            append_images=pal[1:],
            duration=self.durations,
            loop=0,
            optimize=True,
            disposal=1,
        )


def run(base_url: str, out: Path, width: int, colors: int, video: bool) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(
            viewport={"width": VIEW[0], "height": VIEW[1]},
            device_scale_factor=1,
            reduced_motion="no-preference",
            record_video_dir=str(out.parent) if video else None,
            record_video_size={"width": VIEW[0], "height": VIEW[1]} if video else None,
        )
        page = ctx.new_page()
        rec = Recorder(page, width)

        # 1. landing: the hero traces expert vs model outline
        page.goto(base_url, wait_until="networkidle")
        rec.snap(14, every=0.18)
        rec.hold(1400)

        def top() -> None:
            # clicking a control scrolls it into view; bring the image back into frame
            page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
            time.sleep(0.1)

        def segment(snap_while_running: int = 0) -> None:
            """Click Segment and return once the result for *this* run has been fetched."""
            with page.expect_response(
                lambda r: "/api/results/" in r.url and r.status == 200, timeout=90_000
            ):
                page.get_by_role("button", name="Segment this slice").click()
                top()
                if snap_while_running:
                    rec.snap(snap_while_running, every=0.12)
            time.sleep(0.5)  # decode layers + paint
            top()

        # 2. viewer: segment a held-out slice with uncertainty on
        page.get_by_role("link", name="Open the viewer").click()
        page.wait_for_url("**/viewer")
        page.get_by_role("button", name="Segment this slice").wait_for()
        page.get_by_role("button", name=r"Medium lesion").click()
        top()
        rec.snap(1, hold_ms=900)
        segment(snap_while_running=5)
        rec.snap(1, hold_ms=2000)

        # 3. heatmap layers
        for tab, ms in (("Probability", 1500), ("Uncertainty", 2000), ("Grad-CAM", 1500)):
            t = page.get_by_role("tab", name=tab)
            if t.is_enabled():
                t.click()
                top()
                rec.snap(1, hold_ms=ms)
        page.get_by_role("tab", name="None").click()
        top()

        # 4. live re-thresholding in the browser (the readout's area and Dice follow)
        page.get_by_role("slider", name="Threshold").evaluate(
            "el => el.focus({preventScroll: true})"
        )
        for keys in ["ArrowRight"] * 9 + ["ArrowLeft"] * 9:
            for _ in range(3):
                page.keyboard.press(keys)
            rec.snap(1, every=0.1)
        rec.hold(900)

        # 5. a failure case, shown as one
        page.get_by_role("button", name=r"Hard case").click()
        segment()
        rec.snap(1, hold_ms=3000)

        # 6. results page
        page.get_by_role("link", name="Results").first.click()
        page.wait_for_url("**/insights")
        page.wait_for_load_state("networkidle")
        rec.snap(1, hold_ms=1500)
        for _ in range(10):
            page.mouse.wheel(0, 260)
            time.sleep(0.08)
            rec.snap(1, every=0.1)
        rec.hold(1800)

        ctx.close()
        browser.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    rec.save(out, colors)
    print(
        f"{out.relative_to(ROOT)}: {len(rec.frames)} frames, "
        f"{sum(rec.durations) / 1000:.1f} s, {out.stat().st_size / 1e6:.1f} MB"
    )
    if video:
        webms = sorted(out.parent.glob("*.webm"), key=lambda q: q.stat().st_mtime)
        if webms:
            target = out.with_suffix(".webm")
            webms[-1].replace(target)
            print(f"{target.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base-url", default="http://localhost:3000")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "demo.gif")
    ap.add_argument("--width", type=int, default=960, help="GIF width in px")
    ap.add_argument("--colors", type=int, default=128)
    ap.add_argument("--video", action="store_true", help="also keep a full-resolution .webm")
    a = ap.parse_args()
    run(a.base_url.rstrip("/"), a.out, a.width, a.colors, a.video)


if __name__ == "__main__":
    main()
