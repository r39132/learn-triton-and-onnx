# learn-triton-and-onnx

A hands-on learning project for two complementary technologies:

| Technology | What you learn |
|------------|---------------|
| **OpenAI Triton** | Writing GPU kernels in Python (element-wise ops, reductions, GEMM) |
| **ONNX / ONNX Runtime** | Exporting PyTorch models, validating graphs, running cross-platform inference |

The vehicle is a simple multi-class MLP classifier trained on synthetic blob data —
just complex enough to be interesting, simple enough to stay out of your way.

---

## Concepts

Detailed concept guides live in the [`docs/`](docs/) folder:

| Guide | What it covers |
|-------|---------------|
| [Triton Concepts](docs/triton-concepts.md) | GPU execution model, `@triton.jit`, `tl.program_id`, `tl.load`/`tl.store`, element-wise kernels, row reductions, tiled GEMM |
| [ONNX Concepts](docs/onnx-concepts.md) | ONNX graph model, `torch.onnx.export`, opsets, dynamic axes, `onnx.checker`, ONNX Runtime sessions, execution providers, latency benchmarking |

---

## Quick Start

```bash
# 1. Pin Python version (requires pyenv)
pyenv install 3.12
pyenv local 3.12          # writes .python-version

# 2. Install dependencies and pre-commit hooks
make setup

# 3. Copy and review config
cp .env.example .env      # make setup does this automatically if .env is missing

# 4. Run the full pipeline
make all                  # data → train → export → infer

# 5. Open the notebook
make notebook
```

---

## Project Structure

```
learn-triton-and-onnx/
├── .python-version            # pyenv pin (3.12)
├── .env.example               # dotenv template (copy to .env)
├── .env                       # your local config (gitignored)
├── .pre-commit-config.yaml    # ruff lint/format hooks
├── Makefile                   # all workflow targets
├── pyproject.toml             # uv / hatchling build config
│
├── src/learn_triton_onnx/
│   ├── config.py              # reads .env via python-dotenv
│   ├── data.py                # dummy data generation (make_blobs)
│   ├── model.py               # PyTorch MLP classifier
│   ├── train.py               # training loop with early stopping
│   ├── export.py              # torch.onnx.export + onnx.checker
│   ├── infer.py               # ONNX Runtime inference + benchmark
│   └── kernels/
│       ├── relu.py            # Lesson 1 — element-wise kernel
│       ├── softmax.py         # Lesson 2 — row-wise reduction
│       └── matmul.py          # Lesson 3 — tiled GEMM
│
├── scripts/
│   ├── 01_generate_data.py
│   ├── 02_train.py
│   ├── 03_export_onnx.py
│   ├── 04_infer_onnx.py
│   └── 05_triton_demo.py      # GPU required
│
├── notebooks/
│   └── learn_triton_and_onnx.ipynb   # 32-cell guided tour
│
└── tests/
    ├── test_data.py
    ├── test_model.py
    ├── test_export.py
    └── test_infer.py
```

---

## Make Targets

```
make help        show all targets
make setup       create venv, install deps, install pre-commit hooks
make data        generate dummy training data
make train       train the MLP classifier
make export      export model to ONNX
make infer       ONNX Runtime inference + PyTorch comparison
make triton      run Triton kernel benchmarks (GPU required)
make all         full pipeline: data → train → export → infer
make notebook    launch Jupyter
make test        pytest with coverage
make lint        ruff check
make format      ruff format
make typecheck   mypy
make qa          lint + typecheck + tests
make clean       remove generated artifacts
make info        show installed versions
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_SAMPLES` | `2000` | Total rows in the dataset |
| `NUM_FEATURES` | `2` | Input dimensionality |
| `NUM_CLASSES` | `3` | Number of classes |
| `RANDOM_SEED` | `42` | Reproducibility seed |
| `LEARNING_RATE` | `0.01` | Adam learning rate |
| `NUM_EPOCHS` | `200` | Maximum training epochs |
| `BATCH_SIZE` | `64` | Mini-batch size |
| `HIDDEN_DIM` | `64` | Width of each hidden layer |
| `DATA_DIR` | `./data` | Where `.npz` splits are stored |
| `MODEL_DIR` | `./models` | Where `.pt` and `.onnx` files are saved |
| `ENABLE_TRITON` | `0` | Set to `1` to run GPU kernel demos |

---

## Triton Kernels (GPU Only)

Triton requires a CUDA or ROCm GPU.  On CPU-only machines (including most Macs)
the pipeline still runs completely — only `make triton` and the GPU cells in the
notebook are skipped.

To enable:
```bash
# Install triton (not in default deps due to GPU requirement)
uv pip install triton

# Enable in .env
ENABLE_TRITON=1

make triton
```

### Kernel progression

| Lesson | File | Pattern | Triton concepts |
|--------|------|---------|-----------------|
| 1 | `kernels/relu.py` | Element-wise | `program_id`, `arange`, `load/store`, masked OOB |
| 2 | `kernels/softmax.py` | Row reduction | 2-D grid, `tl.max`, `tl.sum`, numeric stability |
| 3 | `kernels/matmul.py` | Tiled GEMM | K-loop, `tl.dot`, pointer arithmetic, `constexpr` tiles |

---

## ONNX Learning Path

1. **Export** (`export.py`) — `torch.onnx.export` traces the model and writes a `.onnx` file.
2. **Validate** — `onnx.checker.check_model` confirms the graph is well-formed.
3. **Inspect** — The notebook walks through graph nodes and input/output metadata.
4. **Infer** — `onnxruntime.InferenceSession` runs the graph with graph-level optimisations.
5. **Benchmark** — Compare latency between PyTorch eager and ORT.

---

## Toolchain

| Tool | Role |
|------|------|
| `pyenv` | Pin Python version via `.python-version` |
| `uv` | Fast package management and virtual environments |
| `python-dotenv` | Load `.env` config at runtime |
| `ruff` | Linting and formatting |
| `mypy` | Static type checking |
| `pytest` | Tests with coverage |
| `pre-commit` | Enforce hygiene before every commit |

> **Note on `jenv`**: this is a pure-Python project with no JVM dependency.
> If you use `jenv` in your shell environment it will not interfere.
