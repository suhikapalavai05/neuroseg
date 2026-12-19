// Perceptual colormaps as 256-entry RGB lookup tables, interpolated from published key stops.

export type ColormapName = "viridis" | "magma" | "turbo";

const STOPS: Record<ColormapName, [number, number, number][]> = {
  viridis: [
    [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
    [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37],
  ],
  magma: [
    [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
    [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191],
  ],
  turbo: [
    [48, 18, 59], [70, 107, 227], [41, 187, 236], [49, 242, 153], [163, 253, 61],
    [237, 208, 58], [251, 128, 34], [210, 49, 5], [122, 4, 3],
  ],
};

const cache = new Map<ColormapName, Uint8ClampedArray>();

export function lut(name: ColormapName): Uint8ClampedArray {
  const hit = cache.get(name);
  if (hit) return hit;
  const stops = STOPS[name];
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    const f = t - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = stops[k][c] * (1 - f) + stops[k + 1][c] * f;
  }
  cache.set(name, out);
  return out;
}

export function cssGradient(name: ColormapName): string {
  const s = STOPS[name];
  return `linear-gradient(90deg, ${s
    .map((c, i) => `rgb(${c.join(" ")}) ${Math.round((i / (s.length - 1)) * 100)}%`)
    .join(", ")})`;
}
