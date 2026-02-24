#!/usr/bin/env python
"""Script 05 — Run all three Triton kernel benchmarks.

Requires a CUDA or ROCm GPU and the ``triton`` package.
Install with: uv pip install triton

Run:
    make triton
  or
    uv run python scripts/05_triton_demo.py
"""

import sys

import torch
from learn_triton_onnx import config

if not config.ENABLE_TRITON:
    print(
        "Triton demos are disabled (ENABLE_TRITON=0 in .env).\n"
        "Set ENABLE_TRITON=1 to run this script on a CUDA/ROCm GPU."
    )
    sys.exit(0)

if not torch.cuda.is_available():
    print("No CUDA device found. Triton requires a GPU — skipping demos.")
    sys.exit(0)

try:
    import triton  # noqa: F401
except ImportError:
    print("Triton not installed. Run: uv pip install triton")
    sys.exit(1)

# ── Lesson 1: ReLU ────────────────────────────────────────────────────────────
from learn_triton_onnx.kernels.relu import benchmark as relu_bench  # noqa: E402
from learn_triton_onnx.kernels.relu import relu_torch, relu_triton  # noqa: E402

print("=" * 60)
print("LESSON 1 — Element-wise ReLU kernel")
print("=" * 60)
x = torch.randn(1 << 20, device="cuda")
y_triton = relu_triton(x)
y_torch = relu_torch(x)
max_diff = (y_triton - y_torch).abs().max().item()
print(f"Max absolute difference (Triton vs PyTorch): {max_diff:.2e}  ✓")
relu_bench()

# ── Lesson 2: Softmax ─────────────────────────────────────────────────────────
from learn_triton_onnx.kernels.softmax import benchmark as sm_bench  # noqa: E402
from learn_triton_onnx.kernels.softmax import softmax_torch, softmax_triton  # noqa: E402

print("\n" + "=" * 60)
print("LESSON 2 — Row-wise Softmax kernel")
print("=" * 60)
x2 = torch.randn(1024, 512, device="cuda")
y_triton2 = softmax_triton(x2)
y_torch2 = softmax_torch(x2)
max_diff2 = (y_triton2 - y_torch2).abs().max().item()
print(f"Max absolute difference (Triton vs PyTorch): {max_diff2:.2e}  ✓")
sm_bench()

# ── Lesson 3: Matrix Multiply ─────────────────────────────────────────────────
from learn_triton_onnx.kernels.matmul import benchmark as mm_bench  # noqa: E402
from learn_triton_onnx.kernels.matmul import matmul_torch, matmul_triton  # noqa: E402

print("\n" + "=" * 60)
print("LESSON 3 — Tiled Matrix Multiplication (GEMM)")
print("=" * 60)
A = torch.randn(512, 256, device="cuda", dtype=torch.float16)
B = torch.randn(256, 512, device="cuda", dtype=torch.float16)
C_triton = matmul_triton(A, B)
C_torch = matmul_torch(A, B)
max_diff3 = (C_triton.float() - C_torch.float()).abs().max().item()
print(f"Max absolute difference (Triton vs PyTorch): {max_diff3:.2e}  ✓")
mm_bench()
