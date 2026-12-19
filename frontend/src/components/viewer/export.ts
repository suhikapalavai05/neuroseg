// PNG and PDF exports, rendered with the same painter as the screen.

import type { SegmentResult } from "@/lib/api";
import { MODEL_SHORT, pm } from "@/lib/format";
import { results } from "@/lib/results";

import { paint, HEAT, type Loaded, type ViewState } from "./paint";

const DISCLAIMER = "Educational project. Not a medical device. Not for diagnosis or clinical decisions.";

function renderComposite(data: Loaded, mask: Uint8Array, view: ViewState, scale = 3): HTMLCanvasElement {
  const pad = 0;
  const band = 34 * (scale / 2);
  const c = document.createElement("canvas");
  c.width = data.width * scale + pad * 2;
  c.height = data.height * scale + band;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#0E1A24";
  ctx.fillRect(0, 0, c.width, c.height);
  paint(ctx, data, mask, view, pad, pad, scale, 1.2 * scale);
  ctx.fillStyle = "#D5DFE7";
  ctx.font = `${11 * (scale / 2)}px "Archivo Variable", Archivo, sans-serif`;
  ctx.textBaseline = "middle";
  const legend = [
    view.showOutline ? "rose: model" : "",
    view.showReference && data.reference ? "green: expert" : "",
    view.heat !== "none" ? HEAT[view.heat].label : "",
    `threshold ${view.threshold.toFixed(2)}`,
  ].filter(Boolean);
  ctx.fillText(`NeuroSeg  |  ${legend.join("  |  ")}`, 8 * (scale / 2), data.height * scale + band * 0.33);
  ctx.fillStyle = "#ffb4c6";
  ctx.fillText(DISCLAIMER, 8 * (scale / 2), data.height * scale + band * 0.75);
  return c;
}

function download(href: string, name: string) {
  const a = document.createElement("a");
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export async function exportPNG(data: Loaded, mask: Uint8Array, view: ViewState) {
  const c = renderComposite(data, mask, view);
  const blob: Blob = await new Promise((r) => c.toBlob((b) => r(b!), "image/png"));
  const url = URL.createObjectURL(blob);
  download(url, `neuroseg-${Date.now()}.png`);
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export interface ReportStats {
  area: number;
  bbox: [number, number, number, number] | null;
  dice: number | null;
}

export async function exportPDF(
  data: Loaded,
  mask: Uint8Array,
  view: ViewState,
  result: SegmentResult,
  stats: ReportStats,
) {
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const W = 210;
  doc.setFillColor(21, 33, 44);
  doc.rect(0, 0, W, 22, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFontSize(16);
  doc.text("NeuroSeg segmentation report", 14, 14);
  doc.setFontSize(9);
  doc.text(new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC", W - 14, 14, { align: "right" });

  doc.setTextColor(154, 91, 0);
  doc.setFontSize(10);
  doc.text(DISCLAIMER, 14, 30);

  const img = renderComposite(data, mask, view, 3).toDataURL("image/png");
  const side = 110;
  doc.addImage(img, "PNG", 14, 36, side, side * ((data.height * 3 + 51) / (data.width * 3)));

  const rows: [string, string][] = [
    ["Model", MODEL_SHORT[result.model] ?? result.model],
    ["Input", result.source.startsWith("demo:") ? `Demo ${result.source.slice(5)}` : "Uploaded slice"],
    ["Image size", `${result.image.width} x ${result.image.height} px`],
    ["Threshold", view.threshold.toFixed(2)],
    ["Flip TTA", result.options.tta ? "on" : "off"],
    ["Predicted area", `${stats.area.toLocaleString("en-US")} px`],
    ["Bounding box", stats.bbox ? `x ${stats.bbox[0]}, y ${stats.bbox[1]}, ${stats.bbox[2]} x ${stats.bbox[3]} px` : "none"],
    ["Max probability", result.stats.max_probability.toFixed(3)],
    ["Mean entropy near lesion", result.stats.mean_entropy_in_region == null ? "n/a" : `${result.stats.mean_entropy_in_region.toFixed(3)} bits`],
    ["Dice vs expert", stats.dice == null ? "n/a (no reference)" : stats.dice.toFixed(3)],
    ["Server time", `${Math.round(result.timing_ms.total)} ms`],
  ];
  let y = 40;
  doc.setTextColor(21, 33, 44);
  doc.setFontSize(9);
  for (const [k, v] of rows) {
    doc.setTextColor(83, 98, 111);
    doc.text(k, 130, y);
    doc.setTextColor(21, 33, 44);
    doc.text(doc.splitTextToSize(v, 66), 130, y + 4.2);
    y += 11;
  }

  let ny = 36 + side * 1.08 + 10;
  doc.setFontSize(9);
  doc.setTextColor(83, 98, 111);
  const notes = [
    "How to read this: the rose outline is the model's prediction at the chosen threshold; the green outline (demo cases only) is the expert segmentation from the dataset.",
    `The model was trained on lower-grade glioma FLAIR MRI (LGG MRI Segmentation, CC BY-NC-SA 4.0) and scored Dice ${pm(results.models.unet_resnet34.metrics.dice)} per patient on ${results.models.unet_resnet34.metrics.n_patients} held-out patients (ResNet34 U-Net). It misses many small lesions and lesions at the top or bottom of a scan, and its uncertainty does not reliably flag those misses.`,
    ...result.warnings,
  ];
  for (const n of notes) {
    const lines = doc.splitTextToSize(n, W - 28);
    doc.text(lines, 14, ny);
    ny += lines.length * 4.4 + 2;
  }
  doc.save(`neuroseg-report-${Date.now()}.pdf`);
}
