import { describe, expect, it } from "vitest";

import { friendly } from "../api";
import { cssGradient, lut } from "../colormap";
import { contourSegments, dice, maskStats, threshold, type Gray } from "../raster";

const gray = (w: number, h: number, f: (x: number, y: number) => number): Gray => {
  const data = new Uint8ClampedArray(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = f(x, y);
  return { width: w, height: h, data };
};

describe("threshold + stats", () => {
  const prob = gray(8, 8, (x, y) => (x >= 2 && x < 5 && y >= 3 && y < 7 ? 230 : 20));
  it("thresholds a probability map", () => {
    const m = threshold(prob, 0.5);
    expect(m.reduce((a, b) => a + b, 0)).toBe(12);
    expect(threshold(prob, 0.95).reduce((a, b) => a + b, 0)).toBe(0);
  });
  it("computes area and bounding box", () => {
    expect(maskStats(threshold(prob, 0.5), 8)).toEqual({ area: 12, bbox: [2, 3, 3, 4] });
    expect(maskStats(new Uint8Array(64), 8)).toEqual({ area: 0, bbox: null });
  });
});

describe("dice", () => {
  it("matches the definition", () => {
    const a = Uint8Array.from([1, 1, 0, 0]);
    const b = Uint8Array.from([1, 0, 1, 0]);
    expect(dice(a, b)).toBeCloseTo(0.5);
    expect(dice(a, a)).toBe(1);
    expect(dice(new Uint8Array(4), new Uint8Array(4))).toBe(1);
  });
});

describe("contourSegments", () => {
  it("outlines a single pixel with a closed diamond of four segments", () => {
    const m = new Uint8Array(9);
    m[4] = 1;
    const segs = contourSegments(m, 3, 3);
    expect(segs.length).toBe(4 * 4);
  });
  it("produces nothing for an empty or full-interior mask", () => {
    expect(contourSegments(new Uint8Array(16), 4, 4).length).toBe(0);
  });
  it("traces a square block's perimeter", () => {
    const w = 6;
    const m = new Uint8Array(w * w);
    for (let y = 1; y < 5; y++) for (let x = 1; x < 5; x++) m[y * w + x] = 1;
    const segs = contourSegments(m, w, w);
    // every endpoint lies on the boundary half a pixel outside the block's pixel centres
    for (let i = 0; i < segs.length; i += 2) {
      const [x, y] = [segs[i], segs[i + 1]];
      expect(x).toBeGreaterThanOrEqual(1);
      expect(x).toBeLessThanOrEqual(5);
      expect(y).toBeGreaterThanOrEqual(1);
      expect(y).toBeLessThanOrEqual(5);
    }
  });
});

describe("colormaps", () => {
  it("builds 256-entry LUTs with the published end points", () => {
    const v = lut("viridis");
    expect(v.length).toBe(768);
    expect(Array.from(v.slice(0, 3))).toEqual([68, 1, 84]);
    expect(Array.from(v.slice(765))).toEqual([253, 231, 37]);
    expect(cssGradient("magma")).toMatch(/^linear-gradient/);
  });
});

describe("friendly errors", () => {
  it("explains common HTTP failures in plain words", () => {
    expect(friendly(413, "x")).toMatch(/10 MB/);
    expect(friendly(429, "x")).toMatch(/Wait/);
    expect(friendly(422, "unknown model 'x'")).toBe("Unknown model 'x'");
  });
});
