"""The job runner, shared by the in-process worker (memory mode) and ``python -m
neuroseg_api.worker`` (Redis mode)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import numpy as np

from neuroseg_api.demo import demo_mask, dice
from neuroseg_api.engine import Engine
from neuroseg_api.imaging import png_data_url
from neuroseg_api.schemas import JobStatus
from neuroseg_api.settings import Settings
from neuroseg_api.store import Store, unpack_image

log = logging.getLogger("neuroseg.worker")


async def process_job(job_id: str, store: Store, engine: Engine, settings: Settings) -> None:
    ttl = settings.result_ttl_s
    job = await store.get_job(job_id)
    if job is None:
        return
    blob = await store.take_input(job_id)  # deletes the pixels as it reads them
    if blob is None:
        await store.update_job(job_id, ttl, status=JobStatus.failed, error="upload expired")
        return
    started = time.time()
    await store.update_job(job_id, ttl, status=JobStatus.running, started_at=started)
    opts: dict[str, Any] = job["options"]
    try:
        image = unpack_image(blob)
        del blob
        result = await asyncio.wait_for(
            asyncio.to_thread(
                engine.segment,
                image,
                job["model"],
                tta=opts["tta"],
                uncertainty=opts["uncertainty"],
                explain=opts["explain"],
                threshold=opts["threshold"],
            ),
            timeout=settings.job_timeout_s,
        )
        result.update(job_id=job_id, source=job["source"], options=opts)
        if job["source"].startswith("demo:"):
            ref = demo_mask(job["source"].split(":", 1)[1])
            if ref is not None:
                pred = _mask_from(result)
                result["reference_mask"] = png_data_url(ref.astype(np.uint8) * 255)
                result["reference_dice"] = dice(pred, ref) if pred is not None else None
        await store.put_result(job_id, result, ttl)
        await store.update_job(job_id, ttl, status=JobStatus.done, finished_at=time.time())
        log.info(
            "job done",
            extra={"job_id": job_id, "model": job["model"], "ms": result["timing_ms"]["total"]},
        )
    except TimeoutError:
        await store.update_job(
            job_id, ttl, status=JobStatus.failed, error="timed out", finished_at=time.time()
        )
        log.warning("job timed out", extra={"job_id": job_id})
    except Exception:  # noqa: BLE001 - report a generic error, log the detail
        log.exception("job failed", extra={"job_id": job_id})
        await store.update_job(
            job_id, ttl, status=JobStatus.failed, error="inference failed", finished_at=time.time()
        )


def _mask_from(result: dict[str, Any]) -> np.ndarray | None:
    import base64

    import cv2

    url: str = result["layers"]["mask"]
    raw = base64.b64decode(url.split(",", 1)[1])
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if arr is None else arr > 127


async def worker_loop(
    store: Store, engine: Engine, settings: Settings, stop: asyncio.Event
) -> None:
    log.info("worker started")
    while not stop.is_set():
        job_id = await store.dequeue(timeout=1.0)
        if job_id:
            await process_job(job_id, store, engine, settings)
    log.info("worker stopped")
