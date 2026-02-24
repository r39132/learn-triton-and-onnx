"""Triton Lesson 1 — Element-wise ReLU kernel.

Concepts covered
----------------
* ``@triton.jit`` decorator and the kernel function signature.
* ``tl.program_id`` — which tile (block) am I?
* ``tl.arange``    — generate a range of indices within the tile.
* ``tl.load`` / ``tl.store`` — masked load and store from/to global memory.
* ``triton.cdiv``  — ceiling-integer division (compute grid size).

Why write a custom ReLU?
------------------------
ReLU is the "Hello World" of Triton because it is purely element-wise —
no communication between elements — which lets you focus entirely on the
memory-access and grid-launch mechanics without worrying about reductions.

Usage
-----
    from learn_triton_onnx.kernels.relu import relu_triton, benchmark
    import torch

    x = torch.randn(1 << 20, device="cuda")
    y = relu_triton(x)
    benchmark(size=1 << 20)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch


def _require_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Triton kernels require a CUDA GPU. "
            "Set ENABLE_TRITON=0 in .env to skip Triton sections."
        )


def relu_torch(x: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation."""
    return torch.relu(x)


def relu_triton(x: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """Element-wise ReLU implemented as a Triton kernel.

    Parameters
    ----------
    x:          1-D float32 tensor on the GPU.
    block_size: Number of elements each program (thread-block) handles.
                Must be a power of two.
    """
    _require_gpu()
    try:
        import triton  # noqa: F401
        import triton.language as tl
    except ImportError as e:
        raise ImportError("Install triton: `uv pip install triton`") from e

    @triton.jit  # type: ignore[untyped-decorator]
    def _kernel(  # type: ignore[no-untyped-def]
        x_ptr,  # pointer to input tensor
        y_ptr,  # pointer to output tensor
        n_elements,  # total number of elements
        BLOCK_SIZE: tl.constexpr,  # compile-time constant
    ) -> None:
        # Each program handles BLOCK_SIZE consecutive elements.
        pid = tl.program_id(axis=0)  # which block am I?
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements  # guard OOB loads

        x_vals = tl.load(x_ptr + offsets, mask=mask)
        y_vals = tl.maximum(x_vals, 0.0)  # ReLU
        tl.store(y_ptr + offsets, y_vals, mask=mask)

    assert x.is_contiguous(), "x must be contiguous"
    y = torch.empty_like(x)
    n = x.numel()
    # Grid = number of blocks needed to cover n elements
    grid = (triton.cdiv(n, block_size),)
    _kernel[grid](x, y, n, BLOCK_SIZE=block_size)
    return y


def benchmark(size: int = 1 << 20, n_warmup: int = 25, n_runs: int = 100) -> None:
    """Compare Triton vs PyTorch ReLU throughput (GB/s)."""
    _require_gpu()
    x = torch.randn(size, device="cuda", dtype=torch.float32)

    def _time(fn: Callable[..., Any]) -> float:
        for _ in range(n_warmup):
            fn(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn(x)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n_runs * 1e3  # ms

    t_triton = _time(relu_triton)
    t_torch = _time(relu_torch)

    # Bandwidth = 2 × n_elements × sizeof(float32) bytes / time
    bytes_per_run = 2 * size * 4
    bw_triton = bytes_per_run / (t_triton * 1e-3) / 1e9
    bw_torch = bytes_per_run / (t_torch * 1e-3) / 1e9

    print(f"\n── ReLU benchmark  (size={size:,}) ─────────────────────────")
    print(f"  Triton : {t_triton:.4f} ms  |  {bw_triton:.1f} GB/s")
    print(f"  PyTorch: {t_torch:.4f} ms  |  {bw_torch:.1f} GB/s")
