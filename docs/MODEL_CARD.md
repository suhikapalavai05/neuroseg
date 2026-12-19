# Model card — NeuroSeg U-Nets

> **Educational project. Not a medical device. Not validated for, and must not be used for,
> diagnosis, treatment planning or any clinical decision.**

## Models

| | `unet_resnet34` (default in the app) | `unet_scratch` (baseline) |
|---|---|---|
| Architecture | U-Net, ResNet34 encoder (ImageNet init), `segmentation_models_pytorch` | U-Net, 4 levels, base 32, random init |
| Parameters | 24.4 M | 7.8 M |
| Input | 128×128×3 (pre-contrast, FLAIR, post-contrast), ImageNet-normalised | same |
| Output | 1 logit per pixel → sigmoid → threshold 0.5, upsampled to input size | same |
| Files | `models/unet_resnet34{,_mc}.onnx`, `_gradcam.pt2` | `models/unet_scratch{,_mc}.onnx`, `_gradcam.pt2` |

Training details: [TRAINING.md](TRAINING.md). Preprocessing contract and file hashes:
`models/manifest.json` (written by `python -m neuroseg.export`).

## Intended use

Demonstrating a reproducible medical-image segmentation workflow (patient-level splits,
per-patient metrics, error analysis, uncertainty, explainability, serving) for learning and
portfolio purposes. Out of scope: any clinical, diagnostic or research-grade measurement use.

## Data

LGG MRI Segmentation (Buda et al.; TCGA-LGG via TCIA): 110 patients with lower-grade glioma,
3,929 axial slices, masks of FLAIR abnormality. Split by patient 78 / 16 / 16 (train / val /
test). License CC BY-NC-SA 4.0 → **non-commercial use only**. See [DATASET.md](DATASET.md).

## Performance (test set: 16 held-out patients, mean ± std across patients)

Trained with the reduced **`cpu-budget`** recipe (128 px, 12 epochs, laptop CPU); scored at native
256 px against the expert masks.

| Metric | `unet_resnet34` | `unet_scratch` |
|---|---:|---:|
| Dice (per patient) | 0.738 ± 0.124 | 0.553 ± 0.325 |
| Dice with horizontal-flip TTA | 0.742 ± 0.125 | 0.549 ± 0.326 |
| Dice of MC-dropout mean (10 samples) | 0.737 ± 0.125 | 0.553 ± 0.325 |
| Recall / precision | 0.828 / 0.703 | 0.608 / 0.638 |
| Tumor-free slices with any false positive | 6.7% | 13.3% |

TTA and MC-averaging change Dice by less than 0.005: not a meaningful gain at this budget.

## Uncertainty (MC-dropout, p = 0.2, 10 samples)

| | `unet_resnet34` | `unet_scratch` |
|---|---:|---:|
| Pixel AUROC: entropy → wrong pixel (1.0 M sampled head pixels) | 0.908 | 0.914 |
| Slice Spearman ρ: mean entropy vs (1 − Dice), 168 tumor slices | 0.03 (p = 0.67) | −0.44 (p < 1e-8) |
| Expected calibration error, deterministic / MC mean | 0.0026 / 0.0052 | 0.0046 / 0.0040 |

How to read this honestly:

* The high **pixel** AUROC is mostly boundary uncertainty: errors concentrate along the tumor
  edge, which is exactly where entropy is high. It does not mean the map finds missed tumors.
* At the **slice** level, uncertainty does **not** flag bad predictions. The worst failures are
  confident misses (an entire tumor predicted as background with near-zero entropy), see
  `reports/explain/*_uncertainty_gradcam.png`. For the scratch model the correlation is even
  negative: confident misses have low entropy, while partly-correct slices have uncertain edges.
* ECE is tiny because > 99% of pixels are easy background; it says little about the tumor region.

So the uncertainty layer in the app is a visual aid for boundary confidence, not a safety signal.

## Explainability (Grad-CAM)

Grad-CAM on the deepest encoder stage (ResNet34 `layer4`: 4×4 at 128 px; scratch bottleneck:
8×8), target = sum of logits over the predicted tumor. On well-segmented slices the map peaks on
the lesion; on failures it is diffuse. The maps are very coarse and are not a localisation
method. Exported as a `torch.export` program because gradients cannot be expressed in an ONNX
inference graph; exported and eager maps match exactly (max difference 0.0 on test slices).

## Known limitations and failure modes

* Small lesions: tumors < 500 px reach a mean Dice of 0.43 with 29% missed entirely (ResNet34).
* Edge slices (outer 20% of a volume): mean Dice 0.29 vs 0.72 in central slices.
* Faint/low-contrast lesions can be missed on every slice of a patient (one test patient: Dice 0.44).
* Hyperintense non-tumor regions occasionally produce false positives.
* Single dataset (5 TCGA institutions, one disease, FLAIR abnormality labels): no evidence of
  generalisation to other scanners, protocols, pathologies or 2-channel / single-channel inputs.
* Trained on a reduced budget; 16 test patients give wide confidence intervals.
* Inputs must follow the dataset's 3-channel convention. Grayscale uploads are replicated to 3
  channels in the app, which is outside the training distribution.

## Ethical considerations

Outputs can look authoritative. The app shows the disclaimer on every result and in exported
reports, strips metadata from uploads and does not retain them beyond the session.
