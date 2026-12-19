export const fmt = (x: number | null | undefined, digits = 3) =>
  x == null || Number.isNaN(x) ? "–" : x.toFixed(digits);

export const pct = (x: number | null | undefined, digits = 1) =>
  x == null || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(digits)}%`;

export const pm = (m: { mean: number; std: number } | undefined, digits = 3) =>
  m ? `${m.mean.toFixed(digits)} ± ${m.std.toFixed(digits)}` : "–";

export const int = (x: number) => x.toLocaleString("en-US");

export const MODEL_LABEL: Record<string, string> = {
  unet_resnet34: "U-Net · ResNet34 encoder (ImageNet)",
  unet_scratch: "U-Net · trained from scratch",
};

export const MODEL_SHORT: Record<string, string> = {
  unet_resnet34: "ResNet34 U-Net",
  unet_scratch: "Scratch U-Net",
};
