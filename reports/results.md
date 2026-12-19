| Metric (test, 16 patients, mean ± std across patients) | U-Net (scratch) | U-Net + ResNet34 (ImageNet) |
|---|---:|---:|
| Dice (per patient) | 0.553 ± 0.325 | 0.738 ± 0.124 |
| IoU (per patient) | 0.442 ± 0.289 | 0.599 ± 0.150 |
| Precision | 0.638 ± 0.314 | 0.703 ± 0.162 |
| Recall | 0.608 ± 0.390 | 0.828 ± 0.165 |
| Dice, tumor-present slices | 0.504 ± 0.302 | 0.680 ± 0.153 |
| False-positive rate, tumor-free slices | 0.133 ± 0.107 | 0.067 ± 0.066 |
| Pooled Dice (all test pixels) | 0.707 | 0.774 |
| Parameters | 7.8 M | 24.4 M |
| Best epoch / epochs run | 11 / 12 | 8 / 12 |
| Median epoch time (cpu, both runs in parallel) | 14.1 min | 13.3 min |

**Paired difference (U-Net + ResNet34 (ImageNet) − U-Net (scratch)), per patient:**

| Metric | Mean Δ | 95% bootstrap CI | Wilcoxon p | B better in |
|---|---:|---:|---:|---:|
| Dice (per patient) | +0.185 | [+0.081, +0.299] | 0.00516 | 12/16 patients |
| IoU (per patient) | +0.157 | [+0.075, +0.243] | 0.00516 | 12/16 patients |
| Dice, tumor-present slices | +0.176 | [+0.077, +0.291] | 0.00336 | 13/16 patients |

Recipe: `cpu-budget` — trained at 128×128 px, evaluated at native 256×256 against the expert masks. Threshold 0.5, no test-time augmentation. Patient-level split `213e237caaf0af8d`.
