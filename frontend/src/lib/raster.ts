// Pixel helpers for the viewer: decode PNG data URLs, threshold, contour and composite.

import { lut, type ColormapName } from "./colormap";

export interface Gray {
  width: number;
  height: number;
  data: Uint8ClampedArray; // one byte per pixel
}

export async function loadRGBA(src: string): Promise<ImageData> {
  const img = new Image();
  img.decoding = "async";
  img.src = src;
  await img.decode();
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height);
}

export async function loadGray(src: string): Promise<Gray> {
  const rgba = await loadRGBA(src);
  return toGray(rgba);
}

export function toGray(rgba: ImageData): Gray {
  const out = new Uint8ClampedArray(rgba.width * rgba.height);
  for (let i = 0; i < out.length; i++) out[i] = rgba.data[i * 4];
  return { width: rgba.width, height: rgba.height, data: out };
}

/** Binary mask (0/1) from an 8-bit probability map; `threshold` in [0, 1]. */
export function threshold(prob: Gray, t: number): Uint8Array {
  const cut = Math.round(t * 255);
  const out = new Uint8Array(prob.data.length);
  for (let i = 0; i < out.length; i++) out[i] = prob.data[i] > cut ? 1 : 0;
  return out;
}

export function maskFromGray(g: Gray): Uint8Array {
  const out = new Uint8Array(g.data.length);
  for (let i = 0; i < out.length; i++) out[i] = g.data[i] > 127 ? 1 : 0;
  return out;
}

export interface MaskStats {
  area: number;
  bbox: [number, number, number, number] | null;
}

export function maskStats(mask: Uint8Array, width: number): MaskStats {
  let area = 0;
  let x0 = Infinity,
    y0 = Infinity,
    x1 = -1,
    y1 = -1;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    area++;
    const x = i % width,
      y = (i / width) | 0;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  return { area, bbox: area ? [x0, y0, x1 - x0 + 1, y1 - y0 + 1] : null };
}

export function dice(a: Uint8Array, b: Uint8Array): number {
  let inter = 0,
    sa = 0,
    sb = 0;
  for (let i = 0; i < a.length; i++) {
    sa += a[i];
    sb += b[i];
    inter += a[i] & b[i];
  }
  return sa + sb === 0 ? 1 : (2 * inter) / (sa + sb);
}

/**
 * Marching squares on a binary mask → line segments in pixel-centre coordinates.
 * Returns a flat array [x1, y1, x2, y2, ...] so the viewer can stroke crisp vector outlines at
 * any zoom instead of upscaling a pixelated edge.
 */
export function contourSegments(mask: Uint8Array, w: number, h: number): Float32Array {
  const segs: number[] = [];
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : mask[y * w + x]);
  for (let y = -1; y < h; y++) {
    for (let x = -1; x < w; x++) {
      const tl = at(x, y),
        tr = at(x + 1, y),
        br = at(x + 1, y + 1),
        bl = at(x, y + 1);
      const code = (tl << 3) | (tr << 2) | (br << 1) | bl;
      if (code === 0 || code === 15) continue;
      // edge midpoints (pixel centres at integer + 0.5)
      const T: [number, number] = [x + 1, y + 0.5];
      const R: [number, number] = [x + 1.5, y + 1];
      const B: [number, number] = [x + 1, y + 1.5];
      const L: [number, number] = [x + 0.5, y + 1];
      const add = (p: [number, number], q: [number, number]) => segs.push(p[0], p[1], q[0], q[1]);
      switch (code) {
        case 1: case 14: add(L, B); break;
        case 2: case 13: add(B, R); break;
        case 3: case 12: add(L, R); break;
        case 4: case 11: add(T, R); break;
        case 5: add(L, T); add(B, R); break;
        case 6: case 9: add(T, B); break;
        case 7: case 8: add(L, T); break;
        case 10: add(T, R); add(L, B); break;
      }
    }
  }
  return new Float32Array(segs);
}

export interface ComposeOptions {
  base: ImageData;
  brightness: number; // -0.5 … 0.5
  contrast: number; // 0.5 … 2
  heat?: { map: Gray; colormap: ColormapName; opacity: number } | null;
  maskFill?: { mask: Uint8Array; rgb: [number, number, number]; opacity: number } | null;
}

/** Native-resolution composite of base image + heatmap + mask fill (outlines are vector). */
export function compose(o: ComposeOptions): ImageData {
  const { width, height } = o.base;
  const out = new ImageData(width, height);
  const src = o.base.data;
  const dst = out.data;
  const table = o.heat ? lut(o.heat.colormap) : null;
  for (let i = 0, p = 0; i < width * height; i++, p += 4) {
    for (let c = 0; c < 3; c++) {
      let v = src[p + c] / 255;
      v = (v - 0.5) * o.contrast + 0.5 + o.brightness;
      dst[p + c] = v * 255;
    }
    if (o.heat && table) {
      const h = o.heat.map.data[i];
      // Values near zero stay transparent so anatomy shows through; opacity ramps in over
      // 5–40% of the range (the colormap itself still spans the full range).
      const a = o.heat.opacity * Math.min(1, Math.max(0, (h - 12) / 90));
      if (a > 0) {
        dst[p] = dst[p] * (1 - a) + table[h * 3] * a;
        dst[p + 1] = dst[p + 1] * (1 - a) + table[h * 3 + 1] * a;
        dst[p + 2] = dst[p + 2] * (1 - a) + table[h * 3 + 2] * a;
      }
    }
    if (o.maskFill && o.maskFill.mask[i]) {
      const a = o.maskFill.opacity;
      dst[p] = dst[p] * (1 - a) + o.maskFill.rgb[0] * a;
      dst[p + 1] = dst[p + 1] * (1 - a) + o.maskFill.rgb[1] * a;
      dst[p + 2] = dst[p + 2] * (1 - a) + o.maskFill.rgb[2] * a;
    }
    dst[p + 3] = 255;
  }
  return out;
}
