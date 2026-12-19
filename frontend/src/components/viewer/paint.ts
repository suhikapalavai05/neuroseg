// Shared renderer for the on-screen lightbox and the PNG/PDF exports.

import { cssGradient, type ColormapName } from "@/lib/colormap";
import { compose, contourSegments, type Gray } from "@/lib/raster";

export type HeatLayer = "none" | "probability" | "uncertainty" | "gradcam";

export const HEAT: Record<Exclude<HeatLayer, "none">, { colormap: ColormapName; label: string; low: string; high: string }> = {
  probability: { colormap: "viridis", label: "Tumor probability", low: "0", high: "1" },
  uncertainty: { colormap: "magma", label: "Uncertainty (entropy)", low: "0 bits", high: "1 bit" },
  gradcam: { colormap: "turbo", label: "Grad-CAM attention", low: "low", high: "high" },
};

export { cssGradient };

export interface Loaded {
  width: number;
  height: number;
  base: ImageData;
  prob: Gray;
  uncertainty?: Gray;
  gradcam?: Gray;
  reference?: Uint8Array;
}

export interface ViewState {
  heat: HeatLayer;
  heatOpacity: number;
  threshold: number;
  showFill: boolean;
  showOutline: boolean;
  showReference: boolean;
  brightness: number;
  contrast: number;
}

export const DEFAULT_VIEW: ViewState = {
  heat: "none",
  heatOpacity: 0.6,
  threshold: 0.5,
  showFill: true,
  showOutline: true,
  showReference: true,
  brightness: 0,
  contrast: 1,
};

export const MODEL_RGB: [number, number, number] = [229, 66, 111];
const MODEL = "#E5426F";
const EXPERT = "#2FBF84";

/** Paint the composite into `ctx` with the image's top-left at (ox, oy), `scale` css px per pixel. */
export function paint(
  ctx: CanvasRenderingContext2D,
  data: Loaded,
  mask: Uint8Array,
  view: ViewState,
  ox: number,
  oy: number,
  scale: number,
  lineWidth = 1.5,
) {
  const heatMap =
    view.heat === "none" ? undefined : view.heat === "probability" ? data.prob : data[view.heat];
  const img = compose({
    base: data.base,
    brightness: view.brightness,
    contrast: view.contrast,
    heat: heatMap && view.heat !== "none" ? { map: heatMap, colormap: HEAT[view.heat].colormap, opacity: view.heatOpacity } : null,
    maskFill: view.showFill ? { mask, rgb: MODEL_RGB, opacity: 0.28 } : null,
  });
  const off = document.createElement("canvas");
  off.width = data.width;
  off.height = data.height;
  off.getContext("2d")!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, ox, oy, data.width * scale, data.height * scale);

  const stroke = (segs: Float32Array, color: string, width: number) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i < segs.length; i += 4) {
      ctx.moveTo(ox + segs[i] * scale, oy + segs[i + 1] * scale);
      ctx.lineTo(ox + segs[i + 2] * scale, oy + segs[i + 3] * scale);
    }
    ctx.stroke();
    ctx.restore();
  };
  // Identity is not colour-only: the expert outline is a wide line with a dark halo, the
  // model outline a thin line on top (plus the model's translucent fill).
  if (view.showReference && data.reference) {
    const segs = contourSegments(data.reference, data.width, data.height);
    stroke(segs, "rgba(14,26,36,0.85)", lineWidth * 2.6);
    stroke(segs, EXPERT, lineWidth * 1.7);
  }
  if (view.showOutline) stroke(contourSegments(mask, data.width, data.height), MODEL, lineWidth);
}
