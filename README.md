<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="NeuroSeg: U-Net brain-tumor segmentation on MRI, with the uncertainty and the failures left in" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tagline-dark.svg">
  <img src="docs/assets/tagline-light.svg" alt="U-Net segments low-grade glioma on brain MRI slices. Dice 0.738 ± 0.124 across 16 held-out patients." height="40">
</picture>

[![CI](https://github.com/suhikapalavai05/neuroseg/actions/workflows/ci.yml/badge.svg)](https://github.com/suhikapalavai05/neuroseg/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-2347C6?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-2347C6?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-serving-2347C6?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async_jobs-2347C6?logo=fastapi&logoColor=white)
![Next.js 14](https://img.shields.io/badge/Next.js-14-15212C?logo=nextdotjs&logoColor=white)
![Docker Compose](https://img.shields.io/badge/docker--compose-4_services-2347C6?logo=docker&logoColor=white)
![Not a medical device](https://img.shields.io/badge/not_a_medical_device-learning_project-9A5B00)

</div>

> [!WARNING]
> **Learning project. Not a medical device. Not for diagnosis, treatment or any clinical
> decision.** The models were trained on a small public research dataset with a reduced CPU
> budget. They fail in ways a clinician would not, and this README shows where.

**Live demo: [neuroseg.vercel.app](https://neuroseg.vercel.app)** (web app on Vercel, API on
Render's free tier). The hosted API serves only the ResNet34 model and has no Grad-CAM, to fit
in 512 MB; after about 15 minutes without visitors it sleeps, so the first request can take
around a minute. Run it locally with Docker for the full feature set.

<p align="center">
  <img src="docs/assets/before-after.gif" alt="Four held-out test slices. A wipe reveals the expert outline (green, wide) and the model outline (rose, thin): Dice 0.96, 0.94 and 0.92 on three of them, and a complete miss on the fourth." width="420">
  <br><sub>Held-out test slices: expert outline in green, model in rose. The fourth case is a confident miss.</sub>
</p>

## Contents

[Overview](#overview) · [Features](#features) · [Demo](#demo) · [Architecture](#architecture) ·
[Results](#results-16-held-out-test-patients) · [Error analysis](#error-analysis) ·
[Uncertainty](#uncertainty-and-explainability) · [Quickstart](#quickstart) ·
[Structure](#project-structure) · [API](#api-reference) · [Limitations](#limitations-and-ethics) ·
[Roadmap](#roadmap) · [Dataset & citations](#dataset-license-and-citations)

## Overview

NeuroSeg segments lower-grade glioma on axial brain MRI slices (pre-contrast, FLAIR and
post-contrast as three channels). It compares a U-Net trained from scratch with a U-Net on an
ImageNet-pretrained ResNet34 encoder and exports both to ONNX. A FastAPI service and a Next.js
viewer then let you run them on held-out slices or your own image, showing:

* the model's outline against the expert's;
* where the model is unsure (MC-dropout entropy);
* what the encoder attended to (Grad-CAM);
* how often and how badly it fails.

The data is the [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
dataset: 110 patients and 3,929 slices, split **by patient** into 78 train, 16 validation and
16 test. No patient appears in two splits, and the test patients were scored once, at the end.

## Features

| Area | What is there |
|---|---|
| **Data** | Kaggle download with a synthetic offline fallback, a frozen patient-level split with a fingerprint, and an [EDA notebook](ml/notebooks/01_eda.ipynb) |
| **Training** | YAML configs, fixed seeds, AMP on CUDA, Dice + BCE, Albumentations, one-cycle AdamW, early stopping on validation Dice |
| **Evaluation** | Per-patient mean ± std, paired bootstrap CI + Wilcoxon, error analysis by size and position, the 20 worst slices |
| **Uncertainty** | Flip TTA, MC-dropout (10 samples), entropy and mutual information, pixel AUROC, calibration (ECE) |
| **Explainability** | Grad-CAM on the encoder, exported with `torch.export` and run with autograd at serving time |
| **Serving** | ONNX Runtime with parity checks against PyTorch, an async job queue (in-process or Redis worker), rate limits, JSON logs and OpenAPI docs |
| **Privacy** | Uploads are decoded to raw pixels, so EXIF and other metadata are dropped. Inputs are deleted when read, and results expire after 30 min or on request |
| **Web** | Viewer with live re-thresholding, heatmap layers, pixel probe, zoom/pan, and PNG + PDF export, plus results and model-card pages. WCAG AA, reduced motion, works down to 360 px |
| **DevOps** | docker-compose (web, API, worker, Redis), multi-stage images (the API has no PyTorch), GitHub Actions, Makefile |

## Demo

<p align="center">
  <img src="docs/assets/demo.gif" alt="Screen recording: the landing page traces the expert and model outlines; in the viewer a medium lesion is segmented (Dice 0.94), then shown as probability, uncertainty and Grad-CAM layers; the threshold slider re-segments live; a hard case is missed with zero uncertainty; the results page scrolls through the error analysis." width="100%">
</p>

Recorded with Playwright against the running app, real API and real model:
`python scripts/record_demo.py` ([source](scripts/record_demo.py)). Nothing is mocked.

## Architecture

```mermaid
flowchart LR
  user([Browser]) -->|HTTPS| web["Next.js 14<br/>viewer, results, model card"]
  web -->|"/api/* proxy<br/>(same origin)"| api["FastAPI<br/>validation, rate limits,<br/>job API"]
  api -->|"enqueue job<br/>raw pixels, TTL 5 min"| redis[("Redis<br/>queue + results<br/>no persistence")]
  redis -->|dequeue| worker["Worker<br/>ONNX Runtime<br/>+ PyTorch for Grad-CAM"]
  worker -->|"result, TTL 30 min"| redis
  api -->|poll / fetch| redis
  models[["models/<br/>*.onnx, *_mc.onnx,<br/>*_gradcam.pt2, manifest.json"]] -.->|read-only mount| api & worker
  train["ml/ (PyTorch)<br/>train → evaluate → export"] -.->|"python -m neuroseg.export"| models
```

<details>
<summary><b>Upload sequence</b></summary>

```mermaid
sequenceDiagram
  autonumber
  participant B as Browser
  participant W as Next.js proxy
  participant A as FastAPI
  participant R as Redis
  participant K as Worker
  B->>W: POST /api/segment (image or demo_id, options)
  W->>A: forward (+ X-Forwarded-For)
  A->>A: rate limit, size and magic-byte checks,<br/>decode to pixels (metadata dropped)
  A->>R: SET input (TTL 300 s), LPUSH job
  A-->>B: 202 {job_id, status_url, result_url}
  K->>R: BRPOP job, GETDEL input
  K->>K: ONNX segmentation (+TTA)<br/>MC-dropout (one batched run)<br/>Grad-CAM (autograd)
  K->>R: SET result (TTL 1800 s)
  loop until done (backoff)
    B->>A: GET /api/jobs/{id}
    A-->>B: queued | running | done | failed
  end
  B->>A: GET /api/results/{id}
  A-->>B: layers (PNG data URLs), stats, timings
  B->>B: render on canvas, re-threshold locally
  opt user deletes
    B->>A: DELETE /api/jobs/{id}
  end
```

</details>

<details>
<summary><b>Training pipeline</b></summary>

```mermaid
flowchart TD
  raw["LGG dataset<br/>110 patients, 3,929 slices"] --> split["Patient-level split, seed 42<br/>78 / 16 / 16 patients<br/>fingerprinted, frozen"]
  split --> aug["Albumentations<br/>flip, affine, elastic,<br/>brightness/contrast"]
  aug --> trainA["U-Net from scratch<br/>7.8 M params"]
  aug --> trainB["U-Net + ResNet34<br/>ImageNet init, 24.4 M"]
  trainA & trainB --> sel["Model selection<br/>mean per-patient Dice<br/>on validation patients"]
  sel --> test["Test patients, scored once<br/>per-patient mean ± std,<br/>paired bootstrap + Wilcoxon"]
  test --> err["Error analysis<br/>size, position, worst 20"]
  test --> unc["TTA, MC-dropout,<br/>calibration, Grad-CAM"]
  sel --> exp["Export: ONNX (det + MC),<br/>torch.export Grad-CAM,<br/>parity-checked manifest"]
```

</details>

<details>
<summary><b>The two U-Nets</b></summary>

Both models end in a 1×1 conv and a sigmoid. Both use Dropout2d(0.2) after every decoder
block, which is what makes MC-dropout possible. Shapes are for the 128 px CPU recipe.

```mermaid
flowchart LR
  subgraph S["U-Net from scratch (base 32, depth 4)"]
    direction LR
    i1["3×128²"] --> e1["32×128²"] --> e2["64×64²"] --> e3["128×32²"] --> e4["256×16²"] --> b1["512×8²<br/>bottleneck"]
    b1 --> d4["256×16²"] --> d3["128×32²"] --> d2["64×64²"] --> d1["32×128²"] --> o1["1×128²"]
    e4 -.skip.-> d4
    e3 -.skip.-> d3
    e2 -.skip.-> d2
    e1 -.skip.-> d1
  end
  subgraph R["U-Net + ResNet34 encoder (ImageNet)"]
    direction LR
    i2["3×128²"] --> r0["conv1<br/>64×64²"] --> r1["layer1<br/>64×32²"] --> r2["layer2<br/>128×16²"] --> r3["layer3<br/>256×8²"] --> r4["layer4<br/>512×4²"]
    r4 --> u4["256×8²"] --> u3["128×16²"] --> u2["64×32²"] --> u1["32×64²"] --> u0["16×128²"] --> o2["1×128²"]
    r3 -.skip.-> u4
    r2 -.skip.-> u3
    r1 -.skip.-> u2
    r0 -.skip.-> u1
  end
```

</details>

## Results (16 held-out test patients)

> [!NOTE]
> **Trained on a reduced CPU budget**: 128 px input and 12 epochs, using all tumor slices plus
> 50% of tumor-free training slices, on a laptop CPU without a GPU. Predictions are scored at the
> native 256 px against the expert masks. The full-budget recipe (256 px, 30 epochs) can be
> reproduced on a free GPU with [02_full_training_gpu.ipynb](ml/notebooks/02_full_training_gpu.ipynb)
> (Kaggle or Colab). Its numbers are not reported because it has not been run.
> Details: [docs/TRAINING.md](docs/TRAINING.md).

| Metric (mean ± std across patients) | U-Net (scratch) | U-Net + ResNet34 (ImageNet) |
|---|---:|---:|
| Dice (per patient) | 0.553 ± 0.325 | **0.738 ± 0.124** |
| IoU (per patient) | 0.442 ± 0.289 | **0.599 ± 0.150** |
| Precision | 0.638 ± 0.314 | **0.703 ± 0.162** |
| Recall | 0.608 ± 0.390 | **0.828 ± 0.165** |
| Dice, tumor-present slices | 0.504 ± 0.302 | **0.680 ± 0.153** |
| False-positive rate, tumor-free slices | 0.133 ± 0.107 | **0.067 ± 0.066** |
| Dice with flip TTA | 0.549 ± 0.326 | 0.742 ± 0.125 |
| Parameters | 7.8 M | 24.4 M |
| ONNX size | 29.6 MB | 93.2 MB |

**Pretrained vs plain encoder (paired, per patient):** Dice +0.185, 95% bootstrap CI
[+0.081, +0.299], Wilcoxon p = 0.005. The pretrained model is better for 12 of 16 patients.
The plain U-Net scores Dice 0 on 3 patients that the pretrained model segments (0.44–0.62). With
16 test patients the interval is wide. Full table: [reports/results.md](reports/results.md).

<details>
<summary>Per-patient comparison and training curves</summary>

![Per-patient Dice, scratch vs pretrained](reports/comparison.png)
![Training curves](reports/training_curves.png)

</details>

## Error analysis

Pretrained model, all 501 test slices ([full report](reports/unet_resnet34/error_analysis.md)):

| Where it fails | Slices | Mean Dice | Missed entirely |
|---|---:|---:|---:|
| Small tumors (< 500 px) | 34 | 0.43 | 29% |
| 500–1,500 px | 61 | 0.66 | 12% |
| 1,500–3,000 px | 41 | 0.75 | 5% |
| Large tumors (> 3,000 px) | 32 | 0.86 | 0% |
| Edge slices (outer 20% of a scan) | 20 | 0.29 | |
| Middle slices | 148 | 0.72 | |

* **False alarms:** 22 of 333 tumor-free slices (6.6%) get a predicted region, with a median of 158 px.
* **The 20 worst slices:** 11 are fully missed tumors, 8 are false alarms and 1 is partial.
  10 of them sit at the edge of a scan, and the misses come mostly from one patient with a
  faint lesion.

<details>
<summary>The 20 worst slices (green = expert, red = model)</summary>

![20 worst slices](reports/unet_resnet34/worst20.png)

</details>

## Uncertainty and explainability

MC-dropout (10 samples, one batched ONNX run) and Grad-CAM on the encoder, measured on the test
patients ([model card](docs/MODEL_CARD.md)):

| | Scratch | ResNet34 |
|---|---:|---:|
| Dice of the MC-dropout mean | 0.553 | 0.737 |
| Pixel AUROC, entropy vs error | 0.914 | 0.908 |
| Slice-level Spearman ρ, uncertainty vs Dice | −0.44 (p < 0.001) | 0.03 (p = 0.67) |
| Calibration error (ECE), deterministic / MC | 0.0046 / 0.0040 | 0.0026 / 0.0052 |

* At the **pixel** level, entropy separates wrong pixels from right ones well (AUROC 0.91).
  The uncertain pixels lie mostly along tumor borders.
* At the **slice** level, the better model's uncertainty does **not** flag its bad slices
  (ρ = 0.03): its worst failures are *confident* misses, like the hard case in the demo (entropy
  0.00 bits). In the viewer, the uncertainty layer helps judge boundaries. It is not a safety signal.
* TTA and MC-averaging change Dice by less than 0.005.

![Uncertainty and Grad-CAM](reports/explain/unet_resnet34_uncertainty_gradcam.png)

`python -m neuroseg.export` writes the deterministic and MC-dropout ONNX graphs and a
`torch.export` Grad-CAM program. Each is verified against PyTorch: max probability difference
4.1e-6, identical masks, identical Grad-CAM.

## Quickstart

<details>
<summary><b>Hosted demo (Render + Vercel)</b></summary>

- **API:** a Render web service (free plan, Docker) built from
  [`deploy/render.Dockerfile`](deploy/render.Dockerfile), with health check `/api/health`. It
  bakes in the ResNet34 files from `deploy/models/` (the only model files in git; refresh them
  with `make deploy-models`) and runs the job queue in-process, without Redis or PyTorch.
- **Web:** a Vercel project with root directory `frontend`, runtime variable
  `NEUROSEG_API_URL=https://neuroseg-api.onrender.com` and build variable
  `NEXT_PUBLIC_MAX_UPLOAD_MB=4` (Vercel functions accept request bodies up to 4.5 MB).

</details>

<details open>
<summary><b>Docker (web + API + worker + Redis)</b></summary>

The model files are not in git (93 MB). Train and export them, or copy an existing `models/`
folder in place.

```bash
make export                    # writes models/*.onnx, *_mc.onnx, *_gradcam.pt2, manifest.json
docker compose up --build      # http://localhost:3000   (API docs: /api/docs)
```

The API image is ONNX-only. Only the worker image ships PyTorch (CPU), which it needs for
Grad-CAM. Redis runs without persistence, so uploads and results never touch disk.

</details>

<details>
<summary><b>Local (no Docker)</b></summary>

```bash
# ML: data, tests, training, evaluation (Python 3.11)
pip install -e "ml[dev,export,data]"
python scripts/download_data.py          # LGG from Kaggle, or a synthetic set when offline
make test
make train-cpu evaluate compare          # reproduces the table above (~3 h on a laptop CPU)
make tta uncertainty export              # uncertainty numbers + serving models in models/

# API (in-process queue, no Redis needed)
pip install -e "backend[dev,explain]"
make api                                 # http://localhost:8000/api/docs

# Web
cd frontend && npm ci && npm run dev     # http://localhost:3000, proxies /api to :8000
```

</details>

<details>
<summary><b>Tests and checks</b></summary>

| Suite | Command | Count |
|---|---|---:|
| ML (synthetic data, no download) | `make test` | 47 |
| API (unit, both stores, Redis worker via fakeredis) | `make api-test` | 35 |
| Web unit (raster, contours, Dice) | `cd frontend && npm test` | 8 |
| Web end-to-end (Playwright, desktop + mobile) | `make web-e2e` | 10 |

Lint and type checks: `make lint typecheck api-lint web-test`. CI runs all of the above and
builds the three images, checking that the API image contains no PyTorch:
[.github/workflows/ci.yml](.github/workflows/ci.yml).

</details>

## Project structure

```
├── ml/                     PyTorch package `neuroseg`
│   ├── neuroseg/           data, models, train, evaluate, error_analysis, uncertainty, explain, export
│   ├── configs/            YAML recipes (full GPU + CPU budget)
│   ├── notebooks/          01_eda, 02_full_training_gpu (Kaggle/Colab)
│   ├── splits/             frozen patient-level split
│   └── tests/
├── backend/                FastAPI service `neuroseg_api` (+ Redis worker), Dockerfile
├── frontend/               Next.js 14 app, Playwright e2e, Dockerfile
├── models/                 exported ONNX / torch.export files + manifest.json (files git-ignored)
├── reports/                every number and figure in this README
├── scripts/                download, split, demo cases, web data, README assets, demo recording
├── docs/                   API, dataset, training, model card, README assets
├── docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

## API reference

| Method | Path | |
|---|---|---|
| `POST` | `/api/segment` | multipart: `file` **or** `demo_id`, plus `model`, `tta`, `uncertainty`, `explain`, `threshold` → `202 {job_id}` |
| `GET` | `/api/jobs/{id}` | `queued`, `running`, `done` or `failed`, with queue position |
| `GET` | `/api/results/{id}` | layers (image, probability, mask, uncertainty, Grad-CAM), stats, timings, warnings |
| `DELETE` | `/api/jobs/{id}` | delete the job and its result now |
| `GET` | `/api/models` | catalogue with test metrics, export parity and capabilities |
| `GET` | `/api/demo` | the bundled held-out cases with their reference Dice |
| `GET` | `/api/health`, `/api/ready` | liveness and readiness (models loaded, store reachable) |

Interactive docs are at `/api/docs` (OpenAPI at `/api/openapi.json`). Details are in
[docs/API.md](docs/API.md): limits, privacy, modes and measured latency. On a laptop CPU, warm,
segmentation takes ~100 ms, 10 MC samples ~0.5 s and Grad-CAM ~0.1 s.

```bash
curl -F demo_id=case-01 -F explain=false localhost:8000/api/segment
```

## Web app

There are four screens:

* a landing page whose hero traces the expert and model outlines on a held-out slice;
* the **viewer**;
* the **results** page;
* the **model card**.

In the viewer, the threshold re-segments in the browser from the probability map. Every number
on the site is generated from `reports/` by [scripts/build_web_data.py](scripts/build_web_data.py).

Lighthouse 12 on the production build, run locally three times per page. Performance is shown
as the range across runs; the other categories scored the same every run.

| Page | Mobile perf. | Desktop perf. | Accessibility / Best practices / SEO |
|---|---:|---:|---|
| `/` | 94–98 | 100 | 100 / 100 / 100 |
| `/viewer` | 71–95 | 74–99 | 100 / 100 / 100 |
| `/insights` | 70–94 | 96–100 | 100 / 100 / 100 |
| `/model` | 75–98 | 96–100 | 100 / 100 / 100 |

The spread most likely comes from the test machine, a shared laptop CPU under simulated
throttling (total blocking time). Even the static model-card page ranged from 75 to 98 on
mobile. The best run of every page is ≥ 94.

## Limitations and ethics

* **Not a medical device.** Nothing here has been validated for clinical use, and the outputs
  must not inform any decision about a person's care.
* **Small data, one source.** The dataset has 110 patients from TCGA-LGG and the test set 16,
  so confidence intervals are wide. The models have not seen other scanners, protocols,
  high-grade tumors or healthy populations.
* **Reduced training budget.** The CPU recipe uses half the resolution and fewer epochs than the
  full recipe. Better numbers are likely with the GPU notebook, but they have not been measured.
* **2D slices.** Each slice is segmented on its own, without 3D context. Most misses are small
  lesions and slices at the edge of a scan.
* **Uncertainty is not a safeguard.** The pretrained model's worst errors are confident: slice
  uncertainty does not predict slice error (ρ = 0.03).
* **Out-of-distribution inputs.** A single-channel or non-MRI upload still produces an output.
  The API warns about single-channel input but cannot detect everything that differs from the
  training data.
* **Privacy.** Uploads are reduced to pixels (metadata dropped), held in memory or Redis only,
  deleted when processed, and results expire after 30 minutes. Do not upload identifiable
  patient images anyway.

## Roadmap

- [ ] Run the full-budget GPU recipe and report it next to the CPU numbers
- [ ] 2.5D input (neighbouring slices as channels) for edge slices and small lesions
- [ ] Out-of-distribution check on uploads (e.g. reconstruction or feature-density score)
- [ ] Per-patient volume view in the viewer
- [ ] Calibrated uncertainty that also flags failures at slice level (e.g. deep ensembles)

## Dataset, license and citations

Images: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
(Buda et al.), derived from TCGA-LGG on [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/),
**CC BY-NC-SA 4.0** (non-commercial, share-alike). The demo slices bundled in
`backend/neuroseg_api/demo_cases/` and the figures in `reports/` and `docs/assets/` are derived
from it under the same terms. Details: [docs/DATASET.md](docs/DATASET.md).

1. Buda M., Saha A., Mazurowski M.A. *Association of genomic subtypes of lower-grade gliomas with
   shape features automatically extracted by a deep learning algorithm.* Computers in Biology and
   Medicine, 2019. doi:10.1016/j.compbiomed.2019.05.002
2. Mazurowski M.A. et al. *Radiogenomics of lower-grade glioma: algorithmically-assessed tumor
   shape is associated with tumor genomic subtypes and patient outcomes in a multi-institutional
   study with The Cancer Genome Atlas data.* Journal of Neuro-Oncology, 2017.
   doi:10.1007/s11060-017-2420-1
3. Clark K. et al. *The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public
   Information Repository.* Journal of Digital Imaging, 2013. doi:10.1007/s10278-013-9622-7
4. Pedano N. et al. *Radiology Data from The Cancer Genome Atlas Low Grade Glioma [TCGA-LGG]
   collection.* The Cancer Imaging Archive, 2016. doi:10.7937/K9/TCIA.2016.L4LTD3TK
5. Ronneberger O., Fischer P., Brox T. *U-Net: Convolutional Networks for Biomedical Image
   Segmentation.* MICCAI, 2015.
6. Gal Y., Ghahramani Z. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in
   Deep Learning.* ICML, 2016.
7. Selvaraju R.R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
   Localization.* ICCV, 2017.

<details>
<summary>Regenerating the README assets</summary>

```bash
python scripts/make_readme_assets.py     # banner, tagline, before/after GIF (needs models/)
python scripts/record_demo.py            # demo.gif from the running app (needs the stack up)
```

The banner and before/after outlines are traced from held-out test slices, and every Dice value
in them is recomputed from the exported model.

</details>
