.DEFAULT_GOAL := help
SHELL         := /bin/bash
PROJECT       := learn-triton-and-onnx
PYTHON        := uv run python
UV            := uv

# ── Helpers ──────────────────────────────────────────────────────────────────
.PHONY: help
help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' \
	  | sort

# ── Setup ─────────────────────────────────────────────────────────────────────
.PHONY: setup
setup: .env ## Create virtualenv and install all dependencies
	$(UV) sync --all-groups
	$(UV) run pre-commit install
	@echo "✓ Environment ready. Run 'source .venv/bin/activate' to activate."

.env:  ## Copy .env.example → .env if .env is missing
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example — review and adjust values.")

# ── Pipeline ─────────────────────────────────────────────────────────────────
.PHONY: data
data:  ## Generate dummy training data
	$(PYTHON) scripts/01_generate_data.py

.PHONY: train
train: data  ## Train the PyTorch MLP classifier
	$(PYTHON) scripts/02_train.py

.PHONY: export
export: train  ## Export trained model to ONNX format
	$(PYTHON) scripts/03_export_onnx.py

.PHONY: infer
infer: export  ## Run inference using ONNX Runtime and compare to PyTorch
	$(PYTHON) scripts/04_infer_onnx.py

.PHONY: triton
triton:  ## Run Triton kernel demos (requires CUDA/ROCm GPU)
	$(PYTHON) scripts/05_triton_demo.py

.PHONY: all
all: data train export infer  ## Run the full pipeline (data → train → export → infer)

# ── Notebook ──────────────────────────────────────────────────────────────────
.PHONY: notebook
notebook:  ## Launch Jupyter notebook
	$(UV) run jupyter notebook notebooks/learn_triton_and_onnx.ipynb

# ── Quality ───────────────────────────────────────────────────────────────────
.PHONY: test
test:  ## Run pytest with coverage
	$(UV) run pytest --cov=learn_triton_onnx --cov-report=term-missing

.PHONY: lint
lint:  ## Lint with ruff
	$(UV) run ruff check .

.PHONY: format
format:  ## Auto-format with ruff
	$(UV) run ruff format .

.PHONY: typecheck
typecheck:  ## Type-check with mypy
	$(UV) run mypy src/

.PHONY: qa
qa: lint typecheck test  ## Run all quality checks (lint + typecheck + tests)

# ── Utilities ─────────────────────────────────────────────────────────────────
.PHONY: clean
clean:  ## Remove generated artifacts (data, models, caches)
	rm -rf data/*.npz data/*.csv models/*.pt models/*.onnx
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache  -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache  -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ Clean."

.PHONY: info
info:  ## Show Python / uv / torch / onnxruntime versions
	@echo "Python: $$($(PYTHON) --version)"
	@echo "uv:     $$($(UV) --version)"
	@$(PYTHON) -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
	@$(PYTHON) -c "import onnxruntime as rt; print('ONNX Runtime:', rt.__version__)"
	@$(PYTHON) -c "import onnx; print('ONNX:', onnx.__version__)"
