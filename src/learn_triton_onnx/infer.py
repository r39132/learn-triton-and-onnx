"""ONNX Runtime inference and correctness/performance comparison.

ONNX Runtime (ORT) is a cross-platform inference engine for ONNX models.
It selects the best *execution provider* (CPU, CUDA, CoreML, …) automatically.

Key teaching points
-------------------
1. ``onnxruntime.InferenceSession`` loads and JIT-compiles the graph.
2. ORT expects ``numpy`` arrays, not ``torch.Tensor`` objects.
3. We compare ORT output against PyTorch to verify correctness.
4. A simple timing loop shows the latency difference between the two.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy.typing as npt
import onnxruntime as ort
import torch

from learn_triton_onnx import config
from learn_triton_onnx.data import load
from learn_triton_onnx.model import MLP


def _pytorch_accuracy(model: MLP, X: npt.NDArray[Any], y: npt.NDArray[Any]) -> float:
    model.eval()
    with torch.no_grad():
        logp = model(torch.from_numpy(X))
    preds = logp.argmax(1).numpy()
    return float((preds == y).mean())


def _ort_accuracy(session: ort.InferenceSession, X: npt.NDArray[Any], y: npt.NDArray[Any]) -> float:
    input_name = session.get_inputs()[0].name
    logp = session.run(None, {input_name: X})[0]
    preds = logp.argmax(axis=1)
    return float((preds == y).mean())


def compare(
    n_features: int = config.NUM_FEATURES,
    n_classes: int = config.NUM_CLASSES,
    hidden_dim: int = config.HIDDEN_DIM,
    model_dir: Path = config.MODEL_DIR,
    n_timing_runs: int = 200,
) -> None:
    """Load the ONNX model, verify correctness, and benchmark latency."""

    onnx_path = model_dir / "classifier.onnx"
    ckpt_path = model_dir / "best_model.pt"
    if not onnx_path.exists():
        raise FileNotFoundError(f"{onnx_path} not found — run `make export` first.")

    X_test, y_test = load("test")

    # ── PyTorch reference ─────────────────────────────────────────────────────
    pt_model = MLP(n_features, n_classes, hidden_dim)
    pt_model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    pt_acc = _pytorch_accuracy(pt_model, X_test, y_test)

    # ── ONNX Runtime ──────────────────────────────────────────────────────────
    # ORT will automatically pick the best available execution provider.
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts)

    providers = session.get_providers()
    ort_acc = _ort_accuracy(session, X_test, y_test)

    print("\n── Accuracy ─────────────────────────────────────────────────")
    print(f"  PyTorch     : {pt_acc:.4f}")
    print(f"  ONNX Runtime: {ort_acc:.4f}  (providers: {providers})")
    assert abs(pt_acc - ort_acc) < 1e-3, "Accuracy mismatch — check export!"

    # ── Latency benchmark ─────────────────────────────────────────────────────
    input_name = session.get_inputs()[0].name

    # PyTorch timing
    pt_model.eval()
    dummy_pt = torch.from_numpy(X_test)
    with torch.no_grad():
        _ = pt_model(dummy_pt)  # warm-up
    t0 = time.perf_counter()
    for _ in range(n_timing_runs):
        with torch.no_grad():
            _ = pt_model(dummy_pt)
    pt_ms = (time.perf_counter() - t0) / n_timing_runs * 1000

    # ORT timing
    _ = session.run(None, {input_name: X_test})  # warm-up
    t0 = time.perf_counter()
    for _ in range(n_timing_runs):
        _ = session.run(None, {input_name: X_test})
    ort_ms = (time.perf_counter() - t0) / n_timing_runs * 1000

    print("\n── Latency (mean over", n_timing_runs, "runs) ───────────────────")
    print(f"  PyTorch     : {pt_ms:.3f} ms")
    print(f"  ONNX Runtime: {ort_ms:.3f} ms")
    speedup = pt_ms / ort_ms
    print(f"  Speed-up    : {speedup:.2f}×")
