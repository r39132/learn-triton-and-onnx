"""Triton GPU kernel examples.

Each sub-module demonstrates a different Triton programming pattern:

  relu.py    – element-wise kernel  (simplest: 1-D tiling)
  softmax.py – row-wise reduction   (2-D tiling + online normalisation)
  matmul.py  – tiled matrix multiply (2-D blocked GEMM)

All kernels include:
  * A Triton ``@triton.jit`` implementation.
  * A PyTorch reference to verify correctness.
  * A ``benchmark()`` function comparing performance.

Triton requires a CUDA or ROCm GPU.
On CPU-only machines these modules are importable but calling their
``benchmark()`` functions will raise a ``RuntimeError``.
"""
