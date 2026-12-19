"""FastAPI application.

    uvicorn neuroseg_api.main:app --port 8000

Educational project. Not a medical device. Not for diagnosis or any clinical decision.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.formparsers import MultiPartParser

from neuroseg_api import DISCLAIMER, __version__
from neuroseg_api.demo import demo_image, demo_meta, demo_path
from neuroseg_api.engine import Engine
from neuroseg_api.imaging import ImageError, decode_upload
from neuroseg_api.jobs import worker_loop
from neuroseg_api.logging_setup import configure_logging, request_id_var
from neuroseg_api.schemas import (
    DemoResponse,
    ErrorBody,
    Health,
    JobCreated,
    JobInfo,
    JobStatus,
    ModelsResponse,
    Ready,
    SegmentOptions,
    SegmentResult,
)
from neuroseg_api.settings import Settings, get_settings
from neuroseg_api.store import Store, make_store, pack_image

log = logging.getLogger("neuroseg.api")
JOB_ID = re.compile(r"^[0-9a-f]{32}$")

DESCRIPTION = f"""
Brain-tumor (lower-grade glioma FLAIR abnormality) segmentation on single MRI slices with a
U-Net served through ONNX Runtime.

**{DISCLAIMER}**

Flow: `POST /api/segment` → poll `GET /api/jobs/{{id}}` → `GET /api/results/{{id}}`.
Uploads are decoded to raw pixels (all metadata dropped), kept only until the worker picks them
up, and results expire after the session TTL. `DELETE /api/jobs/{{id}}` removes them at once.
"""


def create_app(
    settings: Settings | None = None, engine: Engine | None = None, store: Store | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    # Keep uploads up to the size limit in memory (Starlette spools >1 MB to a temp file).
    MultiPartParser.spool_max_size = int(settings.max_upload_mb * 1024 * 1024) + 1

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.engine = engine or Engine(
            settings.models_dir, settings.onnx_threads, settings.mc_samples,
            settings.gradcam_enabled,
        )  # fmt: skip
        app.state.store = store or make_store(settings.redis_url)
        stop = asyncio.Event()
        tasks: list[asyncio.Task[None]] = []
        mode = "redis" if settings.redis_url else "memory"
        runs_worker = mode == "memory" or settings.run_worker_in_api
        if (
            runs_worker
            and settings.warmup
            and settings.default_model in app.state.engine.available()
        ):
            await asyncio.to_thread(app.state.engine.warmup, settings.default_model)
        if runs_worker:
            tasks = [
                asyncio.create_task(worker_loop(app.state.store, app.state.engine, settings, stop))
                for _ in range(settings.worker_concurrency)
            ]
        log.info(
            "api started",
            extra={"mode": mode, "models": app.state.engine.available(), "workers": len(tasks)},
        )
        try:
            yield
        finally:
            stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await app.state.store.close()

    app = FastAPI(
        title="NeuroSeg API",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        # Under /api so the docs are reachable through the frontend's same-origin proxy.
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        openapi_tags=[
            {"name": "segmentation", "description": "Submit slices and fetch results"},
            {"name": "catalogue", "description": "Models and demo cases"},
            {"name": "ops", "description": "Health and readiness"},
        ],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Retry-After", "X-RateLimit-Remaining"],
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id", "")
        rid = rid if re.fullmatch(r"[A-Za-z0-9-]{8,64}", rid) else uuid.uuid4().hex
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            limit = settings.max_upload_mb * 1024 * 1024 + 64 * 1024
            if int(request.headers.get("content-length") or 0) > limit:
                response: Response = JSONResponse({"detail": "upload too large"}, status_code=413)
            else:
                response = await call_next(request)
            route = request.scope.get("route")
            log.info(
                "request",
                extra={
                    "method": request.method,
                    "path": getattr(route, "path", request.url.path),
                    "status": response.status_code,
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                },
            )
            response.headers["X-Request-ID"] = rid
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers.setdefault("Cache-Control", "no-store")
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(ImageError)
    async def image_error(_: Request, exc: ImageError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    def client_key(request: Request) -> str:
        ip = request.client.host if request.client else "unknown"
        if settings.trust_proxy_headers and (fwd := request.headers.get("x-forwarded-for")):
            ip = fwd.split(",")[0].strip()
        return hashlib.sha256(ip.encode()).hexdigest()[:16]  # never store raw IPs

    def rate_limit(scope: str, limit_attr: str) -> Callable[..., Awaitable[None]]:
        async def dep(request: Request, response: Response) -> None:
            limit: int = getattr(settings, limit_attr)
            window = settings.rate_limit_window_s
            count = await request.app.state.store.hit(f"{scope}:{client_key(request)}", window)
            remaining = max(0, limit - count)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            if count > limit:
                retry = int(window - time.time() % window) + 1
                raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(retry)})

        return dep

    default_limit = Depends(rate_limit("all", "rate_limit_default"))
    segment_limit = Depends(rate_limit("segment", "rate_limit_segment"))

    def state(request: Request) -> tuple[Engine, Store]:
        return request.app.state.engine, request.app.state.store

    def check_id(job_id: str) -> str:
        if not JOB_ID.match(job_id):
            raise HTTPException(404, "job not found")
        return job_id

    errors: dict[int | str, dict[str, Any]] = {404: {"model": ErrorBody}, 429: {"model": ErrorBody}}

    # ---- ops -----------------------------------------------------------------------------
    @app.get("/api/health", response_model=Health, tags=["ops"])
    async def health() -> Health:
        return Health(status="ok", version=__version__)

    @app.get("/api/ready", response_model=Ready, tags=["ops"])
    async def ready(request: Request, response: Response) -> Ready:
        engine, store = state(request)
        ok_store = await store.ping()
        models = engine.available()
        is_ready = ok_store and settings.default_model in models
        if not is_ready:
            response.status_code = 503
        return Ready(
            ready=is_ready,
            models=models,
            store=ok_store,
            queue_depth=await store.queue_depth() if ok_store else -1,
            mode="redis" if settings.redis_url else "memory",
        )

    # ---- catalogue -----------------------------------------------------------------------
    @app.get(
        "/api/models", response_model=ModelsResponse, tags=["catalogue"],
        dependencies=[default_limit],
    )  # fmt: skip
    async def models(request: Request, response: Response) -> ModelsResponse:
        engine, store = state(request)
        gradcam = None
        if settings.redis_url and not settings.run_worker_in_api:
            # jobs run in the separate worker: report what it can do, not this process
            caps = await store.get_worker_caps()
            gradcam = bool(caps and caps.get("gradcam"))
        response.headers["Cache-Control"] = "public, max-age=60"
        return ModelsResponse.model_validate(
            {
                "default": settings.default_model,
                "models": engine.describe(gradcam=gradcam),
                "disclaimer": DISCLAIMER,
            }  # fmt: skip
        )

    @app.get(
        "/api/demo", response_model=DemoResponse, tags=["catalogue"], dependencies=[default_limit]
    )
    async def demo(response: Response) -> DemoResponse:
        meta = demo_meta()
        response.headers["Cache-Control"] = "public, max-age=3600"
        return DemoResponse(
            source=meta["source"],
            note=meta["note"],
            cases=[
                {
                    **c,
                    "image_url": f"/api/demo/{c['id']}/image.png",
                    "mask_url": f"/api/demo/{c['id']}/mask.png",
                }  # fmt: skip
                for c in meta["cases"]
            ],
        )

    @app.get(
        "/api/demo/{case_id}/{kind}.png",
        tags=["catalogue"],
        response_class=FileResponse,
        responses=errors,
        dependencies=[default_limit],
    )
    async def demo_file(case_id: str, kind: str) -> FileResponse:
        p = demo_path(case_id, "image" if kind == "image" else "mask") if kind in (
            "image", "mask") else None  # fmt: skip
        if p is None:
            raise HTTPException(404, "demo case not found")
        return FileResponse(p, media_type="image/png",
                            headers={"Cache-Control": "public, max-age=86400"})  # fmt: skip

    # ---- segmentation --------------------------------------------------------------------
    @app.post(
        "/api/segment",
        response_model=JobCreated,
        status_code=202,
        tags=["segmentation"],
        responses={413: {"model": ErrorBody}, 415: {"model": ErrorBody}, **errors},
        dependencies=[default_limit, segment_limit],
    )
    async def segment(
        request: Request,
        file: Annotated[UploadFile | None, File(description="PNG/JPEG/TIFF/BMP/WebP slice")] = None,
        demo_id: Annotated[str | None, Form(description="Use a bundled demo case")] = None,
        model: Annotated[str | None, Form()] = None,
        tta: Annotated[bool, Form()] = False,
        uncertainty: Annotated[bool, Form()] = True,
        explain: Annotated[bool, Form()] = True,
        threshold: Annotated[float | None, Form(ge=0.05, le=0.95)] = None,
    ) -> JobCreated:
        """Queue one MRI slice for segmentation. Send exactly one of `file` or `demo_id`."""
        engine, store = state(request)
        if (file is None) == (demo_id is None):
            raise HTTPException(422, "send exactly one of 'file' or 'demo_id'")
        name = model or settings.default_model
        if name not in engine.available():
            raise HTTPException(422, f"unknown model '{name}'")
        if file is not None:
            limit = int(settings.max_upload_mb * 1024 * 1024)
            data = await file.read(limit + 1)
            await file.close()
            if len(data) > limit:
                raise HTTPException(413, "upload too large")
            image = decode_upload(data, settings.max_side_px, settings.min_side_px)
            del data
            source = "upload"
        else:
            assert demo_id is not None
            maybe = demo_image(demo_id)
            if maybe is None:
                raise HTTPException(404, "demo case not found")
            image, source = maybe, f"demo:{demo_id}"

        opts = SegmentOptions(
            model=name, tta=tta, uncertainty=uncertainty, explain=explain, threshold=threshold
        )
        job_id = uuid.uuid4().hex
        now = time.time()
        await store.put_input(job_id, pack_image(image), settings.input_ttl_s)
        await store.put_job(
            job_id,
            {
                "job_id": job_id,
                "status": JobStatus.queued,
                "model": name,
                "source": source,
                "options": opts.model_dump(),
                "created_at": now,
            },  # fmt: skip
            settings.result_ttl_s,
        )
        await store.enqueue(job_id)
        log.info("job queued", extra={"job_id": job_id, "model": name, "source": source[:4]})
        return JobCreated(
            job_id=job_id,
            status=JobStatus.queued,
            status_url=f"/api/jobs/{job_id}",
            result_url=f"/api/results/{job_id}",
            expires_in_s=settings.result_ttl_s,
        )

    @app.get(
        "/api/jobs/{job_id}", response_model=JobInfo, tags=["segmentation"], responses=errors,
        dependencies=[default_limit],
    )  # fmt: skip
    async def job_status(request: Request, job_id: str = Depends(check_id)) -> JobInfo:
        _, store = state(request)
        job = await store.get_job(job_id)
        if job is None:
            raise HTTPException(404, "job not found or expired")
        info = JobInfo.model_validate(job)
        if info.status == JobStatus.queued:
            info.queue_position = await store.queue_depth()
        return info

    @app.get(
        "/api/results/{job_id}",
        response_model=SegmentResult,
        tags=["segmentation"],
        responses={409: {"model": ErrorBody}, **errors},
        dependencies=[default_limit],
    )
    async def result(request: Request, job_id: str = Depends(check_id)) -> Any:
        _, store = state(request)
        res = await store.get_result(job_id)
        if res is not None:
            return res
        job = await store.get_job(job_id)
        if job is None:
            raise HTTPException(404, "result not found or expired")
        if job["status"] == JobStatus.failed:
            raise HTTPException(409, f"job failed: {job.get('error') or 'unknown error'}")
        raise HTTPException(409, f"job is {job['status']}; poll /api/jobs/{job_id}")

    @app.delete(
        "/api/jobs/{job_id}", status_code=204, tags=["segmentation"], responses=errors,
        dependencies=[default_limit],
    )  # fmt: skip
    async def delete_job(request: Request, job_id: str = Depends(check_id)) -> Response:
        """Delete the job, its result and any pending upload now (instead of waiting for TTL)."""
        _, store = state(request)
        if not await store.delete(job_id):
            raise HTTPException(404, "job not found or expired")
        return Response(status_code=204)

    return app


app = create_app()
