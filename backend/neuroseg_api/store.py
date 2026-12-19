"""Ephemeral job storage + queue. Everything expires: uploads after ``input_ttl``, jobs and
results after ``result_ttl``. Two backends with one interface:

* ``MemoryStore`` — single process (dev, tests, the one-container demo).
* ``RedisStore`` — API and worker processes share Redis (docker-compose).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Protocol

import numpy as np

PREFIX = "neuroseg:"


def pack_image(image: np.ndarray) -> bytes:
    """Raw pixels with a tiny header (no file format, so no metadata can ride along)."""
    h, w, c = image.shape
    return np.array([h, w, c], dtype=np.uint32).tobytes() + image.astype(np.uint8).tobytes()


def unpack_image(blob: bytes) -> np.ndarray:
    h, w, c = (int(v) for v in np.frombuffer(blob[:12], dtype=np.uint32))
    return np.frombuffer(blob[12:], dtype=np.uint8).reshape(h, w, c).copy()


class Store(Protocol):
    async def ping(self) -> bool: ...
    async def put_job(self, job_id: str, job: dict[str, Any], ttl: int) -> None: ...
    async def get_job(self, job_id: str) -> dict[str, Any] | None: ...
    async def update_job(self, job_id: str, ttl: int, **fields: Any) -> None: ...
    async def put_input(self, job_id: str, blob: bytes, ttl: int) -> None: ...
    async def take_input(self, job_id: str) -> bytes | None: ...
    async def put_result(self, job_id: str, result: dict[str, Any], ttl: int) -> None: ...
    async def get_result(self, job_id: str) -> dict[str, Any] | None: ...
    async def delete(self, job_id: str) -> bool: ...
    async def enqueue(self, job_id: str) -> None: ...
    async def dequeue(self, timeout: float) -> str | None: ...
    async def queue_depth(self) -> int: ...
    async def hit(self, key: str, window_s: int) -> int: ...
    # What the worker process can do (Redis mode: the API image has no PyTorch, the worker does)
    async def set_worker_caps(self, caps: dict[str, Any], ttl: int) -> None: ...
    async def get_worker_caps(self) -> dict[str, Any] | None: ...
    async def close(self) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, tuple[float, Any]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()

    def _set(self, key: str, value: Any, ttl: int) -> None:
        self._sweep()
        self._data[key] = (time.monotonic() + ttl, value)

    def _get(self, key: str) -> Any:
        item = self._data.get(key)
        if item is None:
            return None
        if item[0] <= time.monotonic():
            self._data.pop(key, None)
            return None
        return item[1]

    def _sweep(self) -> None:
        now = time.monotonic()
        for k in [k for k, (exp, _) in self._data.items() if exp <= now]:
            self._data.pop(k, None)

    async def ping(self) -> bool:
        return True

    async def put_job(self, job_id: str, job: dict[str, Any], ttl: int) -> None:
        self._set("job:" + job_id, dict(job), ttl)

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self._get("job:" + job_id)
        return dict(job) if job is not None else None

    async def update_job(self, job_id: str, ttl: int, **fields: Any) -> None:
        job = self._get("job:" + job_id)
        if job is not None:
            self._set("job:" + job_id, {**job, **fields}, ttl)

    async def put_input(self, job_id: str, blob: bytes, ttl: int) -> None:
        self._set("input:" + job_id, blob, ttl)

    async def take_input(self, job_id: str) -> bytes | None:
        blob = self._get("input:" + job_id)
        self._data.pop("input:" + job_id, None)
        return blob

    async def put_result(self, job_id: str, result: dict[str, Any], ttl: int) -> None:
        self._set("result:" + job_id, result, ttl)

    async def get_result(self, job_id: str) -> dict[str, Any] | None:
        return self._get("result:" + job_id)

    async def delete(self, job_id: str) -> bool:
        found = False
        for p in ("job:", "input:", "result:"):
            found = self._data.pop(p + job_id, None) is not None or found
        return found

    async def enqueue(self, job_id: str) -> None:
        await self._queue.put(job_id)

    async def dequeue(self, timeout: float) -> str | None:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout)
        except TimeoutError:
            return None

    async def queue_depth(self) -> int:
        return self._queue.qsize()

    async def hit(self, key: str, window_s: int) -> int:
        bucket = f"rl:{key}:{int(time.time() // window_s)}"
        count = int(self._get(bucket) or 0) + 1
        self._set(bucket, count, window_s)
        return count

    async def set_worker_caps(self, caps: dict[str, Any], ttl: int) -> None:
        self._set("worker_caps", caps, ttl)

    async def get_worker_caps(self) -> dict[str, Any] | None:
        caps: dict[str, Any] | None = self._get("worker_caps")
        return caps

    async def close(self) -> None:
        self._data.clear()


class RedisStore:
    def __init__(self, url: str | None = None, client: Any = None) -> None:
        if client is None:
            import redis.asyncio as aioredis

            client = aioredis.from_url(url or "redis://localhost:6379/0")
        self.r = client

    @staticmethod
    def _k(kind: str, job_id: str) -> str:
        return f"{PREFIX}{kind}:{job_id}"

    async def ping(self) -> bool:
        try:
            return bool(await self.r.ping())
        except Exception:  # noqa: BLE001
            return False

    async def put_job(self, job_id: str, job: dict[str, Any], ttl: int) -> None:
        await self.r.set(self._k("job", job_id), json.dumps(job), ex=ttl)

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        raw = await self.r.get(self._k("job", job_id))
        return json.loads(raw) if raw else None

    async def update_job(self, job_id: str, ttl: int, **fields: Any) -> None:
        job = await self.get_job(job_id)
        if job is not None:
            await self.put_job(job_id, {**job, **fields}, ttl)

    async def put_input(self, job_id: str, blob: bytes, ttl: int) -> None:
        await self.r.set(self._k("input", job_id), blob, ex=ttl)

    async def take_input(self, job_id: str) -> bytes | None:
        return await self.r.getdel(self._k("input", job_id))

    async def put_result(self, job_id: str, result: dict[str, Any], ttl: int) -> None:
        await self.r.set(self._k("result", job_id), json.dumps(result), ex=ttl)

    async def get_result(self, job_id: str) -> dict[str, Any] | None:
        raw = await self.r.get(self._k("result", job_id))
        return json.loads(raw) if raw else None

    async def delete(self, job_id: str) -> bool:
        n = await self.r.delete(*(self._k(k, job_id) for k in ("job", "input", "result")))
        return bool(n)

    async def enqueue(self, job_id: str) -> None:
        await self.r.lpush(PREFIX + "queue", job_id)

    async def dequeue(self, timeout: float) -> str | None:
        item = await self.r.brpop([PREFIX + "queue"], timeout=max(1, int(timeout)))
        if not item:
            return None
        value = item[1]
        return value.decode() if isinstance(value, bytes) else str(value)

    async def queue_depth(self) -> int:
        return int(await self.r.llen(PREFIX + "queue"))

    async def hit(self, key: str, window_s: int) -> int:
        bucket = f"{PREFIX}rl:{key}:{int(time.time() // window_s)}"
        async with self.r.pipeline(transaction=True) as pipe:
            pipe.incr(bucket)
            pipe.expire(bucket, window_s)
            count, _ = await pipe.execute()
        return int(count)

    async def set_worker_caps(self, caps: dict[str, Any], ttl: int) -> None:
        await self.r.set(PREFIX + "worker:caps", json.dumps(caps), ex=ttl)

    async def get_worker_caps(self) -> dict[str, Any] | None:
        raw = await self.r.get(PREFIX + "worker:caps")
        return json.loads(raw) if raw else None

    async def close(self) -> None:
        await self.r.aclose()


def make_store(redis_url: str | None) -> Store:
    return RedisStore(redis_url) if redis_url else MemoryStore()
