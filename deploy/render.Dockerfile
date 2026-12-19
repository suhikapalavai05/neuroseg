# syntax=docker/dockerfile:1.7
# Single-container API for Render's free tier (512 MB): ONNX Runtime only, in-process job queue,
# ResNet34 model baked in. No PyTorch, so Grad-CAM reports as unavailable. Build context: repo root.
FROM python:3.11-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH
COPY backend/pyproject.toml /src/
COPY backend/neuroseg_api /src/neuroseg_api
RUN pip install /src

FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 app
COPY --from=build /venv /venv
COPY --chown=app:app deploy/models/ /models/
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    NEUROSEG_MODELS_DIR=/models \
    NEUROSEG_DEFAULT_MODEL=unet_resnet34 \
    NEUROSEG_LOG_JSON=true \
    NEUROSEG_ONNX_THREADS=1 \
    NEUROSEG_TRUST_PROXY_HEADERS=true \
    PORT=10000
USER app
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn neuroseg_api.main:app --host 0.0.0.0 --port ${PORT} --no-server-header"]
