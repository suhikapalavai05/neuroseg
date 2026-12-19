# syntax=docker/dockerfile:1.7
# Two runtime targets from one file:
#   api     ONNX Runtime only (no PyTorch, no training stack)  -> docker build --target api
#   worker  + PyTorch CPU for Grad-CAM autograd                 -> docker build --target worker
# Model files are mounted at /models (see docker-compose.yml); they are not baked in.

FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# ---- dependency builds --------------------------------------------------------------------
FROM base AS build
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH
COPY pyproject.toml ./
COPY neuroseg_api ./neuroseg_api
RUN pip install .

FROM build AS build-worker
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5"

# ---- runtime images -----------------------------------------------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 app
ENV PATH=/venv/bin:$PATH \
    NEUROSEG_MODELS_DIR=/models \
    NEUROSEG_LOG_JSON=true
USER app

FROM runtime AS worker
COPY --from=build-worker /venv /venv
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import neuroseg_api" || exit 1
CMD ["python", "-m", "neuroseg_api.worker"]

FROM runtime AS api
COPY --from=build /venv /venv
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1
CMD ["uvicorn", "neuroseg_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
