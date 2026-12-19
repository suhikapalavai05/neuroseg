# NeuroSeg — common tasks. Override PY to use a specific interpreter, e.g. `make PY=.venv/bin/python test`.
PY ?= python

.PHONY: help setup data data-synthetic split lint typecheck test

help:
	@echo "setup           install the ml package with dev extras"
	@echo "data            download LGG (falls back to synthetic)"
	@echo "data-synthetic  generate the offline synthetic dataset"
	@echo "split           (re)create split files (refuses to overwrite)"
	@echo "lint/typecheck/test             ML checks (test runs on synthetic data)"
	@echo "train-cpu evaluate compare      reproduce the reported results"
	@echo "tta uncertainty export          uncertainty numbers + serving models in models/"
	@echo "api api-worker api-test api-lint  FastAPI service"
	@echo "web web-build web-test web-e2e  Next.js app"
	@echo "readme-assets demo              regenerate README animations"
	@echo "docker compose up --build       full stack on http://localhost:3000"

setup:
	$(PY) -m pip install -e "ml[dev,export,data]"

data:
	$(PY) scripts/download_data.py

data-synthetic:
	$(PY) scripts/download_data.py --source synthetic

split:
	$(PY) scripts/make_split.py --data-root raw/lgg --out ml/splits/lgg_split.json
	$(PY) scripts/make_split.py --data-root synthetic/lgg_like --out ml/splits/synthetic_split.json

lint:
	$(PY) -m ruff check ml scripts --config ml/pyproject.toml
	$(PY) -m ruff format --check ml scripts --config ml/pyproject.toml

typecheck:
	cd ml && $(PY) -m mypy neuroseg

test:
	cd ml && $(PY) -m pytest -q

.PHONY: train-cpu evaluate compare
train-cpu:
	cd ml && $(PY) -m neuroseg.train --config ml/configs/unet_scratch_cpu.yaml
	cd ml && $(PY) -m neuroseg.train --config ml/configs/unet_resnet34_cpu.yaml

evaluate:
	cd ml && $(PY) -m neuroseg.evaluate --run-dir ml/runs/unet_scratch
	cd ml && $(PY) -m neuroseg.evaluate --run-dir ml/runs/unet_resnet34

compare:
	cd ml && $(PY) -m neuroseg.compare --a unet_scratch --b unet_resnet34

.PHONY: tta uncertainty export
tta:
	$(PY) -m neuroseg.evaluate --run-dir ml/runs/unet_scratch --tta
	$(PY) -m neuroseg.evaluate --run-dir ml/runs/unet_resnet34 --tta

uncertainty:
	$(PY) -m neuroseg.uncertainty_eval --run-dir ml/runs/unet_scratch
	$(PY) -m neuroseg.uncertainty_eval --run-dir ml/runs/unet_resnet34

export:
	$(PY) -m neuroseg.export --runs unet_scratch unet_resnet34

# ---- backend ---------------------------------------------------------------------------
.PHONY: api api-worker api-test api-lint demo-cases
api:
	cd backend && $(PY) -m uvicorn neuroseg_api.main:app --reload --port 8000

api-worker:
	cd backend && $(PY) -m neuroseg_api.worker

api-test:
	cd backend && $(PY) -m pytest -q

api-lint:
	cd backend && $(PY) -m ruff check . && $(PY) -m ruff format --check . && $(PY) -m mypy neuroseg_api tests

demo-cases:
	$(PY) scripts/make_demo_cases.py

# ---- frontend --------------------------------------------------------------------------
.PHONY: web web-build web-test web-e2e web-data
web:
	cd frontend && npm run dev

web-build:
	cd frontend && npm ci && npm run build

web-test:
	cd frontend && npm run lint && npm run typecheck && npm test

web-e2e:
	cd frontend && npx playwright test

web-data:          # regenerate frontend/src/data + figures from reports/ and models/
	$(PY) scripts/build_web_data.py

# ---- README assets ---------------------------------------------------------------------
.PHONY: readme-assets demo
readme-assets:     # banner, tagline, before/after GIF from real slices + the exported model
	$(PY) scripts/make_readme_assets.py

demo:              # docs/assets/demo.gif from the running stack (make api + make web, or compose)
	$(PY) scripts/record_demo.py --base-url http://localhost:3000

# ---- hosted demo -----------------------------------------------------------------------
.PHONY: deploy-models
deploy-models:     # copy the ResNet34 serving files into deploy/models (baked into the Render image)
	cp models/manifest.json models/unet_resnet34.onnx models/unet_resnet34_mc.onnx deploy/models/
