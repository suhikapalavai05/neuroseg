# NeuroSeg API

FastAPI + ONNX Runtime. Interactive docs at `/api/docs` (Swagger) and `/api/redoc`; the schema is at
`/api/openapi.json`.

> Educational project. Not a medical device. Not for diagnosis, treatment or any clinical decision.

## Flow

```
POST /api/segment            → 202 {job_id, status_url, result_url}
GET  /api/jobs/{job_id}      → {status: queued|running|done|failed, queue_position, ...}
GET  /api/results/{job_id}   → 200 result | 409 not finished / failed | 404 unknown or expired
DELETE /api/jobs/{job_id}    → 204, removes the job and its result now
```

`POST /api/segment` is `multipart/form-data` with exactly one of:

| field | |
|---|---|
| `file` | PNG, JPEG, TIFF, BMP or WebP slice, ≤ 10 MB, 32–2048 px per side |
| `demo_id` | a bundled case from `GET /api/demo` (the result then includes the expert mask and Dice) |

and optional `model` (from `GET /api/models`), `tta` (default false), `uncertainty` (true),
`explain` (true) and `threshold` (0.05–0.95, default 0.5).

The result holds PNG data-URL layers at the input's resolution: `image` (the cleaned input),
`probability`, `mask`, `uncertainty` (MC-dropout predictive entropy, 10 samples) and `gradcam`. It
also has `stats` (area, bounding box, components, confidence), `timing_ms`, `warnings` and the
disclaimer.

Other endpoints: `GET /api/models` (catalogue with test metrics and parity checks),
`GET /api/demo` + `/api/demo/{id}/image.png|mask.png`, `GET /api/health` (liveness) and
`GET /api/ready` (models loaded, store reachable; 503 otherwise).

## Privacy

* Uploads are decoded straight to raw pixels, so EXIF/DICOM-style tags, ICC profiles and text
  chunks are dropped, and the original bytes are never written to disk (multipart spooling is
  kept in memory up to the size limit).
* The pixels wait in the store for at most `NEUROSEG_INPUT_TTL_S` (300 s) and are deleted the
  moment the worker reads them.
* Results expire after `NEUROSEG_RESULT_TTL_S` (30 min), or immediately on `DELETE`.
* Logs carry request ids, routes, status and timings: no file names, pixels, or client IPs.
  Rate limiting keys on a truncated SHA-256 of the client address.

## Modes

| | memory (default) | redis (docker-compose) |
|---|---|---|
| set | nothing | `NEUROSEG_REDIS_URL=redis://redis:6379/0` |
| queue / store | in-process `asyncio` | Redis list + keys with TTL |
| worker | runs inside the API process | `python -m neuroseg_api.worker` (separate container) |
| Grad-CAM | if PyTorch is installed | worker image ships PyTorch (CPU); API image is ONNX-only |

Grad-CAM needs gradients, which ONNX inference graphs cannot express, so it runs the exported
`torch.export` program with autograd. Without PyTorch the server reports `gradcam: false` in
`/api/models` and returns the other layers. In Redis mode the catalogue reports what the
*worker* can do: each worker publishes its capabilities every 15 s with a 45 s TTL, so Grad-CAM
shows as available only while a PyTorch worker is running.

## Measured latency

Laptop CPU (i7-1255U), ResNet34 at 128 px, 256×256 input, 2 ONNX threads, warm:

| step | ms |
|---|---:|
| segmentation (+ flip-TTA) | ~100 |
| MC-dropout, 10 samples (one batched run) | ~450–550 |
| Grad-CAM (autograd on exported program) | ~95 |
| total per slice incl. PNG encoding | ~700–850 |

## Configuration

All settings are environment variables with the `NEUROSEG_` prefix; see
[`backend/neuroseg_api/settings.py`](../backend/neuroseg_api/settings.py) and `.env.example`.
