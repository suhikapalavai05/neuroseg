from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuroseg_api.main import create_app
from neuroseg_api.settings import Settings
from neuroseg_api.store import MemoryStore, RedisStore, pack_image, unpack_image
from tests.conftest import encode, lesion_image, wait_done


def upload(client: TestClient, data: bytes, **form: str) -> Any:
    return client.post("/api/segment", files={"file": ("slice.png", data, "image/png")}, data=form)


def test_health_ready_and_openapi(client: TestClient) -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.get("/api/ready").json()
    assert r["ready"] and r["mode"] == "memory" and r["models"] == ["tiny"]
    spec = client.get("/api/openapi.json").json()
    for path in ("/api/segment", "/api/jobs/{job_id}", "/api/results/{job_id}", "/api/models",
                 "/api/demo"):  # fmt: skip
        assert path in spec["paths"]
    assert "Not a medical device" in spec["info"]["description"]


def test_models_endpoint(client: TestClient) -> None:
    body = client.get("/api/models").json()
    assert body["default"] == "tiny" and body["models"][0]["name"] == "tiny"
    assert "Not a medical device" in body["disclaimer"]


def test_full_upload_flow_and_delete(client: TestClient) -> None:
    r = upload(client, encode(lesion_image()), tta="true")
    assert r.status_code == 202, r.text
    job = r.json()
    assert client.get(f"/api/results/{job['job_id']}").status_code in (200, 409)
    info = wait_done(client, job["job_id"])
    assert info["status"] == "done" and info["source"] == "upload"
    res = client.get(job["result_url"]).json()
    assert res["stats"]["tumor_detected"] is True
    assert res["options"]["tta"] is True
    assert res["layers"]["image"].startswith("data:image/png;base64,")
    assert res["reference_mask"] is None
    assert client.delete(f"/api/jobs/{job['job_id']}").status_code == 204
    assert client.get(job["result_url"]).status_code == 404
    assert client.get(job["status_url"]).status_code == 404


def test_upload_is_not_kept_after_processing(client: TestClient) -> None:
    job = upload(client, encode(lesion_image())).json()
    wait_done(client, job["job_id"])
    store = client.app.state.store  # type: ignore[attr-defined]
    assert asyncio.run(store.take_input(job["job_id"])) is None


def test_demo_flow(client: TestClient) -> None:
    demo = client.get("/api/demo").json()
    assert len(demo["cases"]) >= 1 and "CC BY-NC-SA" in demo["source"]
    case = demo["cases"][0]
    img = client.get(case["image_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(case["mask_url"]).status_code == 200
    job = client.post("/api/segment", data={"demo_id": case["id"], "explain": "false"}).json()
    assert wait_done(client, job["job_id"])["source"] == f"demo:{case['id']}"
    res = client.get(job["result_url"]).json()
    assert res["reference_mask"] is not None and 0 <= res["reference_dice"] <= 1


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/api/demo/case-99/image.png", 404),
        ("/api/demo/..%2Fsecrets/image.png", 404),
        ("/api/demo/case-01/other.png", 404),
    ],  # fmt: skip
)
def test_demo_file_validation(client: TestClient, path: str, status: int) -> None:
    assert client.get(path).status_code == status


def test_input_validation(client: TestClient) -> None:
    assert client.post("/api/segment").status_code == 422  # neither file nor demo
    both = client.post(
        "/api/segment",
        files={"file": ("a.png", encode(lesion_image()), "image/png")},
        data={"demo_id": "case-01"},
    )
    assert both.status_code == 422
    assert upload(client, b"%PDF-1.4").status_code == 415
    assert upload(client, encode(lesion_image()), model="nope").status_code == 422
    assert upload(client, encode(lesion_image()), threshold="0.99").status_code == 422
    assert client.post("/api/segment", data={"demo_id": "case-77"}).status_code == 404


def test_unknown_and_malformed_job_ids(client: TestClient) -> None:
    assert client.get("/api/jobs/" + "0" * 32).status_code == 404
    assert client.get("/api/jobs/not-an-id").status_code == 404
    assert client.get("/api/results/../../etc").status_code == 404


def test_upload_size_limit(settings: Settings) -> None:
    s = settings.model_copy(update={"max_upload_mb": 0.01})
    with TestClient(create_app(s)) as c:
        big = encode(np.random.default_rng(0).integers(0, 255, (200, 200, 3), np.uint8))
        assert upload(c, big).status_code == 413


def test_rate_limit(settings: Settings) -> None:
    s = settings.model_copy(update={"rate_limit_segment": 2})
    with TestClient(create_app(s)) as c:
        codes = [c.post("/api/segment", data={"demo_id": "case-01"}).status_code for _ in range(3)]
        assert codes == [202, 202, 429]
        r = c.post("/api/segment", data={"demo_id": "case-01"})
        assert "Retry-After" in r.headers


def test_request_id_and_security_headers(client: TestClient) -> None:
    r = client.get("/api/health", headers={"X-Request-ID": "abcdef12-3456"})
    assert r.headers["X-Request-ID"] == "abcdef12-3456"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert len(client.get("/api/health").headers["X-Request-ID"]) == 32


def test_failed_job_reports_generic_error(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as c:
        app.state.engine.segment = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        job = upload(c, encode(lesion_image())).json()
        info = wait_done(c, job["job_id"])
        assert info["status"] == "failed" and info["error"] == "inference failed"
        r = c.get(job["result_url"])
        assert r.status_code == 409 and "boom" not in r.text


# ---- stores ------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["memory", "redis"])
def test_store_contract(kind: str) -> None:
    async def run() -> None:
        store = MemoryStore() if kind == "memory" else RedisStore(
            client=fakeredis.FakeAsyncRedis())  # fmt: skip
        img = lesion_image(40)
        await store.put_job("j1", {"status": "queued"}, ttl=60)
        await store.update_job("j1", 60, status="done")
        assert (await store.get_job("j1"))["status"] == "done"  # type: ignore[index]
        await store.put_input("j1", pack_image(img), ttl=60)
        blob = await store.take_input("j1")
        assert blob is not None and np.array_equal(unpack_image(blob), img)
        assert await store.take_input("j1") is None
        await store.put_result("j1", {"x": 1}, ttl=60)
        assert await store.get_result("j1") == {"x": 1}
        await store.enqueue("j1")
        assert await store.queue_depth() == 1
        assert await store.dequeue(1) == "j1"
        assert await store.dequeue(0.05 if kind == "memory" else 1) is None
        assert [await store.hit("k", 60) for _ in range(3)] == [1, 2, 3]
        assert await store.delete("j1") and not await store.delete("j1")
        await store.close()

    asyncio.run(run())


def test_memory_store_expiry() -> None:
    async def run() -> None:
        store = MemoryStore()
        await store.put_result("j", {"a": 1}, ttl=0)
        await asyncio.sleep(0.05)
        assert await store.get_result("j") is None

    asyncio.run(run())


def test_redis_mode_with_separate_worker(settings: Settings, models_dir: Path) -> None:
    """API enqueues into Redis; a separate worker loop (as in docker-compose) processes it."""
    from neuroseg_api.engine import Engine
    from neuroseg_api.jobs import process_job

    server = fakeredis.FakeServer()
    s = settings.model_copy(update={"redis_url": "redis://fake"})
    api_store = RedisStore(client=fakeredis.FakeAsyncRedis(server=server))
    with TestClient(create_app(s, store=api_store)) as c:
        assert c.get("/api/ready").json()["mode"] == "redis"
        job = upload(c, encode(lesion_image()), explain="false").json()
        assert c.get(job["status_url"]).json()["status"] == "queued"

        async def work() -> None:
            wstore = RedisStore(client=fakeredis.FakeAsyncRedis(server=server))
            job_id = await wstore.dequeue(1)
            assert job_id is not None and job_id == job["job_id"]
            await process_job(job_id, wstore, Engine(models_dir, 1, 4), s)

        asyncio.run(work())
        assert c.get(job["status_url"]).json()["status"] == "done"
        assert c.get(job["result_url"]).json()["stats"]["tumor_detected"]


def test_redis_mode_reports_worker_capabilities(settings: Settings, models_dir: Path) -> None:
    """The ONNX-only API image cannot run Grad-CAM; /api/models must report the worker's."""
    from neuroseg_api.engine import Engine
    from neuroseg_api.worker import advertise

    server = fakeredis.FakeServer()
    s = settings.model_copy(update={"redis_url": "redis://fake"})
    api_engine = Engine(models_dir, 1, 4, gradcam_enabled=False)  # like the API container
    api_store = RedisStore(client=fakeredis.FakeAsyncRedis(server=server))
    with TestClient(create_app(s, engine=api_engine, store=api_store)) as c:

        def caps() -> list[bool]:
            return [m["capabilities"]["gradcam"] for m in c.get("/api/models").json()["models"]]

        assert caps() == [False]  # no worker alive yet

        async def heartbeat_once() -> None:
            stop = asyncio.Event()
            wstore = RedisStore(client=fakeredis.FakeAsyncRedis(server=server))
            task = asyncio.create_task(advertise(wstore, Engine(models_dir, 1, 4), stop))
            await asyncio.sleep(0.05)
            stop.set()
            await task

        asyncio.run(heartbeat_once())
        assert caps() == [True]  # the key expires with the worker (TTL), see worker.advertise
