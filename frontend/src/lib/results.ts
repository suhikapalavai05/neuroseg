import hero from "@/data/hero.json";
import raw from "@/data/results.json";

export interface MeanStd {
  mean: number;
  std: number;
  n?: number;
}

export interface ModelResults {
  metrics: Record<string, MeanStd> & { n_patients: number; slice_level: Record<string, number> };
  tta: Record<string, MeanStd>;
  uncertainty: {
    mc_samples: number;
    dice_deterministic: MeanStd;
    dice_mc_mean: MeanStd;
    pixel_auroc_entropy_vs_error: number;
    pixel_sample_size: number;
    slice_spearman_entropy_vs_1_minus_dice: { rho: number; p: number; n_slices: number };
    ece_deterministic: number;
    ece_mc_mean: number;
  };
  error_analysis: {
    tumor_slices_by_size: { bin: string; n: number; mean_dice: number; missed_fraction: number }[];
    tumor_slices_by_position: Record<"middle" | "edge", { n: number; mean_dice: number }>;
    empty_slices: { n: number; fp_slices: number; fp_slice_rate: number; median_fp_px: number };
    worst: { k: number; kinds: Record<string, number>; small_tumor: number; edge_slice: number };
  };
  per_patient: { patient: string; dice: number; tumor_slices: number; recall: number | null }[];
  history: Record<string, number>[];
  serving: {
    params: number;
    img_size: number;
    checkpoint_epoch: number;
    recipe: string;
    onnx_mb: number;
    parity: Record<string, number | boolean>;
  };
}

export interface PairedStat {
  n_patients: number;
  mean_diff: number;
  ci95: [number, number];
  wilcoxon_p: number;
  b_better_patients: number;
}

export const results = raw as unknown as {
  comparison: Record<string, PairedStat>;
  models: Record<"unet_scratch" | "unet_resnet34", ModelResults>;
};

export const heroData = hero as {
  size: number;
  expert: string;
  model: string;
  dice: number;
  case: string;
};

export function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
