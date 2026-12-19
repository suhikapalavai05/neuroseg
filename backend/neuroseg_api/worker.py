"""Standalone worker for Redis mode (docker-compose ``worker`` service).

NEUROSEG_REDIS_URL=redis://redis:6379/0 python -m neuroseg_api.worker
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal

from neuroseg_api.engine import Engine
from neuroseg_api.jobs import worker_loop
from neuroseg_api.logging_setup import configure_logging
from neuroseg_api.settings import get_settings
from neuroseg_api.store import RedisStore

log = logging.getLogger("neuroseg.worker")

CAPS_EVERY_S = 15


async def advertise(store: RedisStore, engine: Engine, stop: asyncio.Event) -> None:
    """Publish this worker's capabilities with a TTL, so the API reports them only while a
    worker is alive."""
    while not stop.is_set():
        await store.set_worker_caps(engine.capabilities(), ttl=3 * CAPS_EVERY_S)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), CAPS_EVERY_S)


async def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    if not settings.redis_url:
        raise SystemExit("NEUROSEG_REDIS_URL is required for the standalone worker")
    engine = Engine(
        settings.models_dir, settings.onnx_threads, settings.mc_samples, settings.gradcam_enabled
    )
    for name in engine.available():
        engine.warmup(name)
    store = RedisStore(settings.redis_url)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows
            loop.add_signal_handler(sig, stop.set)
    log.info(
        "worker ready", extra={"models": engine.available(), "gradcam": engine.gradcam_enabled}
    )
    try:
        await asyncio.gather(
            advertise(store, engine, stop),
            *(
                worker_loop(store, engine, settings, stop)
                for _ in range(settings.worker_concurrency)
            ),
        )
    finally:
        await store.close()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
