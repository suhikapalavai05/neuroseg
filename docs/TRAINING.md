# Training & evaluation

## Models

| | Model A: `unet_scratch` | Model B: `unet_resnet34` |
|---|---|---|
| Architecture | U-Net, 4 down/up levels, base 32 channels, BatchNorm | U-Net decoder on a ResNet34 encoder (`segmentation_models_pytorch`) |
| Init | random | encoder pretrained on ImageNet |
| Regularisation | Dropout2d(0.2) after every decoder block | same |
| Peak LR (one-cycle, AdamW, wd 1e-4) | 1e-3 | 3e-4 |

Both use Dice + BCE loss (weights 1:1), batch 16, ImageNet normalisation, the same
augmentations (horizontal flip, affine rotate ±15° / scale ±10% / shift ±5%, elastic,
brightness/contrast), seed 42, and the same frozen patient-level split. Model selection = best
mean per-patient Dice on the **validation** patients; the test patients are used once, at the end.

## Recipes

| Recipe | Configs | Image size | Train slices | Epochs (early stop) | Where |
|---|---|---|---|---|---|
| `full` | `unet_scratch.yaml`, `unet_resnet34.yaml` | 256 | all 2,847 | 30 (patience 8) | GPU — [02_full_training_gpu.ipynb](../ml/notebooks/02_full_training_gpu.ipynb) |
| `cpu-budget` | `*_cpu.yaml` | 128 | all 1,001 tumor slices + 50% of tumor-free (1,947) | 12 (patience 4) | laptop CPU (i7-1255U), both models in parallel |

**The reported results use `cpu-budget`.** The development machine has no GPU, so training at
256 px for 30 epochs was not feasible. Predictions are still evaluated at the native 256×256
resolution against the original expert masks (probabilities are upsampled bilinearly). Mixed
precision is enabled in the configs but only takes effect on CUDA.

```bash
python -m neuroseg.train --config ml/configs/unet_scratch_cpu.yaml
python -m neuroseg.train --config ml/configs/unet_resnet34_cpu.yaml
python -m neuroseg.evaluate --run-dir ml/runs/unet_scratch
python -m neuroseg.evaluate --run-dir ml/runs/unet_resnet34
python -m neuroseg.compare --a unet_scratch --b unet_resnet34
```

## Metric definitions

* Per-slice TP/FP/FN at native resolution, threshold 0.5.
* **Dice / IoU / precision / recall (per patient)**: counts pooled over all slices of a patient
  (volumetric), then mean ± std across the test patients.
* **Dice, tumor-present slices**: mean slice Dice over slices whose ground truth is non-empty,
  per patient, then mean ± std across patients.
* **False-positive rate, tumor-free slices**: fraction of tumor-free slices with any predicted
  pixel.
* A slice with empty ground truth and empty prediction scores Dice = 1.
* **Paired difference** (B − A): per-patient difference, percentile bootstrap 95% CI
  (10,000 resamples) and Wilcoxon signed-rank p-value. With 16 test patients, the CI is wide.
