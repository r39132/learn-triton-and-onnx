"""Triton Lesson 2 — Row-wise Softmax kernel.

Concepts covered
----------------
* 2-D grid: ``tl.program_id(axis=0)`` selects a *row*.
* Online (numerically stable) softmax in a single pass using:
    max subtraction → exp → sum → division
* ``tl.sum`` and ``tl.max`` — cross-element reductions within a tile.
* When ``n_cols`` fits in SRAM (``BLOCK_SIZE >= n_cols``) the entire
  row is loaded into registers: the ideal case for Triton.

Why softmax?
-----------
Softmax is the canonical "reduction" kernel — it forces you to reason
about data-dependent values (the row max and row sum) that must be
computed before the final output can be written.  This teaches the
*load → reduce → write* pattern that appears in layer-norm, attention
scores, and many other deep-learning ops.

Usage
-----
    from learn_triton_onnx.kernels.softmax import softmax_triton, benchmark
    import torch

    x = torch.randn(1024, 512, device="cuda")
    p = softmax_triton(x)
    benchmark(n_rows=1024, n_cols=512)
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import torch


def _require_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Triton kernels require a CUDA GPU.")


def softmax_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=1)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    """Row-wise softmax via a Triton kernel.

    Constraint: ``n_cols`` must fit in a single tile
    (i.e., ``n_cols <= BLOCK_SIZE``).  For production use see
    the Triton online-softmax tutorial for the multi-pass variant.
    """
    _require_gpu()
    try:
        import triton  # noqa: F401
        import triton.language as tl
    except ImportError as e:
        raise ImportError("Install triton: `uv pip install triton`") from e

    @triton.jit  # type: ignore[untyped-decorator]
    def _kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        y_ptr,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)  # one program per row
        row_start = row * n_cols
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        # Load the row (pad OOB lanes with -inf so they don't affect max/sum)
        x_row = tl.load(x_ptr + row_start + cols, mask=mask, other=-float("inf"))

        # Numerically stable softmax: subtract row max before exponentiation
        row_max = tl.max(x_row, axis=0)
        x_row = x_row - row_max
        exp_row = tl.exp(x_row)
        row_sum = tl.sum(exp_row, axis=0)
        y_row = exp_row / row_sum

        tl.store(y_ptr + row_start + cols, y_row, mask=mask)

    assert x.ndim == 2 and x.is_contiguous()
    n_rows, n_cols = x.shape
    # BLOCK_SIZE must be a power-of-two >= n_cols
    block_size = int(2 ** math.ceil(math.log2(n_cols)))
    y = torch.empty_like(x)
    _kernel[(n_rows,)](x, y, n_cols, BLOCK_SIZE=block_size)
    return y


def benchmark(n_rows: int = 1024, n_cols: int = 512, n_warmup: int = 25, n_runs: int = 100) -> None:
    """Compare Triton vs PyTorch row-wise softmax throughput."""
    _require_gpu()
    x = torch.randn(n_rows, n_cols, device="cuda")

    def _time(fn: Callable[..., Any]) -> float:
        for _ in range(n_warmup):
            fn(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn(x)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n_runs * 1e3

    t_triton = _time(softmax_triton)
    t_torch = _time(softmax_torch)

    print(f"\n── Softmax benchmark  ({n_rows}×{n_cols}) ───────────────────")
    print(f"  Triton : {t_triton:.4f} ms")
    print(f"  PyTorch: {t_torch:.4f} ms")
