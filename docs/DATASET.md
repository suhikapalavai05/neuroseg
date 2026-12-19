# Dataset: LGG MRI Segmentation

| | |
|---|---|
| Source | Kaggle [`mateuszbuda/lgg-mri-segmentation`](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation), derived from TCGA-LGG images on [TCIA](https://www.cancerimagingarchive.net/) |
| Content | 110 patients (lower-grade glioma), 3,929 axial slices, 256×256, 3 channels: pre-contrast, FLAIR, post-contrast |
| Labels | Manual FLAIR-abnormality masks drawn by a researcher and verified by a board-certified radiologist (per the original paper) |
| License | CC BY-NC-SA 4.0 (non-commercial, share-alike) — check the Kaggle page for the current terms |

## Getting the data

```bash
python scripts/download_data.py               # Kaggle via kagglehub, falls back to synthetic
python scripts/download_data.py --zip lgg-mri-segmentation.zip   # manual download
python scripts/download_data.py --source synthetic               # offline fallback only
```

Data is written under `$NEUROSEG_DATA_DIR` (default `<repo>/data`). On Windows without long-path
support, point it at a short path (e.g. `C:\nsdata`) — LGG file names are long.

## Synthetic fallback

`neuroseg.data.synthetic` writes procedurally generated "volumes" in the same folder layout
so tests, CI and the demo run fully offline. It is **not** MRI; numbers computed on it are not
reported anywhere as results.

## Patient-level split

`ml/splits/lgg_split.json` — 78 / 16 / 16 patients (train / val / test), seed 42, stratified by
per-patient tumor burden. Grouping uses the TCGA patient barcode (`TCGA_XX_YYYY`), so two studies
of one patient can never be split apart. The file is frozen: `scripts/make_split.py` refuses to
overwrite it without `--force`.

## Citations

If you use this dataset, cite:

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
