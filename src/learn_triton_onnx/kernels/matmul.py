"""Triton Lesson 3 — Tiled Matrix Multiplication (GEMM).

Concepts covered
----------------
* 2-D *launch grid*: each program computes one (BLOCK_M × BLOCK_N) output tile.
* Pointer arithmetic for strided 2-D tensors.
* The *K-loop*: iterating over the shared dimension in tiles of BLOCK_K.
* ``tl.dot`` — efficient warp-level matrix multiply (maps to Tensor Cores on Ampere+).
* ``tl.constexpr`` to express tile sizes as compile-time constants.
* ``num_stages`` / ``num_warps`` — occupancy tuning parameters.

Why matrix multiplication?
--------------------------
Matrix multiplication is the most compute-intensive operation in modern
deep learning.  Understanding the blocked GEMM algorithm is essential for
writing high-performance attention kernels (FlashAttention) and custom
linear layers.  This kernel achieves close to cuBLAS throughput on large
matrices.

Usage
-----
    from learn_triton_onnx.kernels.matmul import matmul_triton, benchmark
    import torch

    A = torch.randn(512, 256, device="cuda", dtype=torch.float16)
    B = torch.randn(256, 512, device="cuda", dtype=torch.float16)
    C = matmul_triton(A, B)
    benchmark(M=512, K=256, N=512)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch


def _require_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Triton kernels require a CUDA GPU.")


def matmul_torch(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return A @ B


def matmul_triton(
    A: torch.Tensor,
    B: torch.Tensor,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
    num_stages: int = 2,
    num_warps: int = 4,
) -> torch.Tensor:
    """Compute C = A @ B using a tiled Triton GEMM kernel.

    Both A and B must be 2-D, contiguous, float16 tensors on CUDA.
    """
    _require_gpu()
    try:
        import triton  # noqa: F401
        import triton.language as tl
    except ImportError as e:
        raise ImportError("Install triton: `uv pip install triton`") from e

    @triton.jit  # type: ignore[untyped-decorator]
    def _kernel(  # type: ignore[no-untyped-def]
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        # ── Identify the output tile this program computes ────────────────────
        pid_m = tl.program_id(0)  # row-tile index
        pid_n = tl.program_id(1)  # col-tile index

        # Ranges of row / column indices in this tile
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # Accumulator (float32 for numerical stability)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # ── K-loop: accumulate partial dot products ───────────────────────────
        for k_start in range(0, K, BLOCK_K):
            rk = k_start + tl.arange(0, BLOCK_K)

            # Load tiles from A and B (with OOB masking)
            a_mask = (rm[:, None] < M) & (rk[None, :] < K)
            b_mask = (rk[:, None] < K) & (rn[None, :] < N)

            a_tile = tl.load(
                a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak,
                mask=a_mask,
                other=0.0,
            )
            b_tile = tl.load(
                b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn,
                mask=b_mask,
                other=0.0,
            )

            acc += tl.dot(a_tile, b_tile)

        # ── Write result tile ─────────────────────────────────────────────────
        c_mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(
            c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn,
            acc.to(tl.float16),
            mask=c_mask,
        )

    assert A.ndim == B.ndim == 2
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, f"Shape mismatch: A is ({M},{K}), B is ({K2},{N})"
    assert A.is_contiguous() and B.is_contiguous()

    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _kernel[grid](
        A,
        B,
        C,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        C.stride(0),
        C.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_stages=num_stages,
        num_warps=num_warps,
    )
    return C


def benchmark(
    M: int = 512,
    K: int = 256,
    N: int = 512,
    n_warmup: int = 25,
    n_runs: int = 100,
) -> None:
    """Compare Triton GEMM vs torch.matmul throughput (TFLOPS)."""
    _require_gpu()
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    flops = 2 * M * N * K  # multiply-add counted as 2 ops

    def _time(fn: Callable[..., Any]) -> float:
        for _ in range(n_warmup):
            fn(A, B)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            fn(A, B)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n_runs  # seconds

    t_triton = _time(matmul_triton)
    t_torch = _time(matmul_torch)

    tflops_triton = flops / t_triton / 1e12
    tflops_torch = flops / t_torch / 1e12

    print(f"\n── GEMM benchmark  ({M}×{K} × {K}×{N}) ──────────────────")
    print(f"  Triton : {t_triton * 1e3:.4f} ms  |  {tflops_triton:.2f} TFLOPS")
    print(f"  PyTorch: {t_torch * 1e3:.4f} ms  |  {tflops_torch:.2f} TFLOPS")
