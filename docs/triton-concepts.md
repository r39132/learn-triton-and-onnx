# OpenAI Triton — Core Concepts

Triton is a Python-embedded language and compiler for writing **custom GPU kernels**. Its goal is to give you CUDA-level performance while hiding the low-level thread/warp/shared-memory complexity behind a higher-level tile-based programming model.

This document walks through the mental model and key APIs using the three kernels in this project as concrete examples.

---

## 1. The GPU Execution Model

### CPU vs GPU thinking

On a CPU you write a loop that processes elements one at a time. On a GPU, thousands of lightweight threads run simultaneously — but writing correct, fast CUDA requires managing warps, shared memory banks, and thread synchronization manually.

Triton sits in between: you write a **kernel function** that describes what a single **program** (a block of threads) should do, and the hardware runs many such programs in parallel automatically.

```
Your kernel describes:         Hardware runs:
 "one program handles          many programs in parallel,
  BLOCK_SIZE elements"   →     each on a different chunk
```

### Programs and the grid

When you launch a Triton kernel you supply a **grid** — the number of program instances to run. Each program gets a unique integer ID via `tl.program_id(axis)`.

```python
# Grid of 1024 programs, one per row of a matrix
_kernel[(1024,)](...)           # 1-D grid

# Grid of (M_tiles × N_tiles) programs for GEMM
_kernel[(cdiv(M, BM), cdiv(N, BN))](...)  # 2-D grid
```

---

## 2. Core API Reference

### `@triton.jit`

Decorates a Python function to compile it as a GPU kernel. The compiler traces the function, lowers it to LLVM IR, and then to PTX (NVIDIA) or AMDGPU ISA.

```python
import triton
import triton.language as tl

@triton.jit
def my_kernel(ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    ...
```

### `tl.program_id(axis)`

Returns the index of the current program in the launch grid along the given axis. This is how a kernel knows *which* chunk of work it owns.

```python
pid = tl.program_id(axis=0)   # → 0, 1, 2, … (grid_size - 1)
```

### `tl.arange(start, end)`

Generates a **vector** of consecutive integers `[start, end)` within a program. Unlike NumPy, the range must have a compile-time-known, power-of-two length.

```python
BLOCK_SIZE = 1024
offsets = tl.arange(0, BLOCK_SIZE)  # shape (1024,)
```

### `tl.load` / `tl.store`

Read from / write to global GPU memory. The `mask` argument is critical: tensors are rarely a perfect multiple of `BLOCK_SIZE`, so out-of-bounds lanes must be masked off.

```python
vals = tl.load(ptr + offsets, mask=offsets < n, other=0.0)
tl.store(ptr + offsets, vals, mask=offsets < n)
```

### `tl.constexpr`

A type annotation that tells the Triton compiler to treat a parameter as a **compile-time constant** rather than a runtime value. This is required for sizes used in `tl.arange` and tile dimensions in `tl.dot`.

```python
def _kernel(..., BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)   # OK — BLOCK_SIZE is constexpr
```

### `triton.cdiv(a, b)`

Ceiling integer division — the standard way to compute the grid size:

```python
grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
```

---

## 3. Pattern 1 — Element-wise: ReLU

**File:** `src/learn_triton_onnx/kernels/relu.py`

Element-wise operations are the "Hello World" of Triton. Every program reads `BLOCK_SIZE` elements, applies a pointwise function, and writes results back. There is no communication between programs.

### Kernel annotated

```python
@triton.jit
def _relu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Step 1: Which chunk does this program own?
    pid = tl.program_id(axis=0)

    # Step 2: Compute the memory offsets for this chunk
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Step 3: Guard against reading past the end of the tensor
    mask = offsets < n_elements

    # Step 4: Load → compute → store
    x_vals = tl.load(x_ptr + offsets, mask=mask)
    y_vals = tl.maximum(x_vals, 0.0)          # ReLU
    tl.store(y_ptr + offsets, y_vals, mask=mask)
```

### Grid launch

```python
n = x.numel()
grid = (triton.cdiv(n, block_size),)   # e.g. 1_048_576 / 1024 = 1024 programs
_relu_kernel[grid](x, y, n, BLOCK_SIZE=block_size)
```

### Key concepts

| Concept | Where it appears |
|---------|-----------------|
| `program_id` + `arange` | Each program computes its own slice of indices |
| Masked load/store | Handles tensors whose size is not divisible by `BLOCK_SIZE` |
| `cdiv` for grid | Standard formula: `ceil(n / BLOCK_SIZE)` programs |

---

## 4. Pattern 2 — Row Reduction: Softmax

**File:** `src/learn_triton_onnx/kernels/softmax.py`

Reductions require aggregating values within a tile before writing output. Softmax is the canonical example because it needs both a maximum (for numerical stability) and a sum over each row.

### Why numerical stability matters

Naïve softmax: `exp(x) / sum(exp(x))` overflows for large `x`.
Stable version: `exp(x - max(x)) / sum(exp(x - max(x)))` — mathematically equivalent, never overflows.

### Kernel annotated

```python
@triton.jit
def _softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    # One program per row
    row = tl.program_id(0)
    row_start = row * n_cols
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    # Load the entire row (pad OOB lanes with -inf so they don't skew max/sum)
    x_row = tl.load(x_ptr + row_start + cols, mask=mask, other=-float("inf"))

    # Numerically stable softmax in registers
    row_max = tl.max(x_row, axis=0)   # scalar reduction across the tile
    x_row   = x_row - row_max         # shift (broadcasts scalar to vector)
    exp_row = tl.exp(x_row)
    row_sum = tl.sum(exp_row, axis=0) # another scalar reduction
    y_row   = exp_row / row_sum

    tl.store(y_ptr + row_start + cols, y_row, mask=mask)
```

### Grid launch

```python
n_rows, n_cols = x.shape
block_size = next_power_of_two(n_cols)
_softmax_kernel[(n_rows,)](x, y, n_cols, BLOCK_SIZE=block_size)
# Grid shape: (n_rows,) — one program per row
```

### Key concepts

| Concept | Where it appears |
|---------|-----------------|
| 2-D data, 1-D grid | Each program owns one row; columns are the reduction dimension |
| `tl.max` / `tl.sum` | Cross-element reductions within the tile (executed in warp hardware) |
| `-float("inf")` padding | OOB lanes are harmless because max(-inf) and exp(-inf)=0 |
| Single-pass | The whole row fits in registers — load once, reduce, store once |

---

## 5. Pattern 3 — Tiled GEMM: Matrix Multiplication

**File:** `src/learn_triton_onnx/kernels/matmul.py`

Matrix multiplication (`C = A @ B`) is the foundational kernel of deep learning. It is compute-bound rather than memory-bound, so the key idea is to **tile** the matrices into small blocks that fit in SRAM (shared memory / L1 cache) and accumulate partial dot products.

### The tiled algorithm

```
C[i,j] = sum_k A[i,k] * B[k,j]

Tile it:
  For each (pid_m, pid_n):        ← 2-D grid, one program per output tile
    acc = zeros(BLOCK_M, BLOCK_N)
    For k_start in 0, BLOCK_K, 2*BLOCK_K, …:   ← K-loop
        a_tile = A[pid_m*BM:(pid_m+1)*BM, k_start:k_start+BK]
        b_tile = B[k_start:k_start+BK, pid_n*BN:(pid_n+1)*BN]
        acc += a_tile @ b_tile    ← tl.dot (Tensor Core)
    C[pid_m*BM:(pid_m+1)*BM, pid_n*BN:(pid_n+1)*BN] = acc
```

### Kernel annotated (simplified)

```python
@triton.jit
def _matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Identify which output tile this program computes
    pid_m = tl.program_id(0)   # row-tile index
    pid_n = tl.program_id(1)   # col-tile index

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row indices in C
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col indices in C

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K-loop: iterate over the shared dimension in tiles of BLOCK_K
    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)

        # Pointer arithmetic for 2-D strided tensors
        a_tile = tl.load(a_ptr + rm[:, None]*stride_am + rk[None, :]*stride_ak,
                         mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b_tile = tl.load(b_ptr + rk[:, None]*stride_bk + rn[None, :]*stride_bn,
                         mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)

        acc += tl.dot(a_tile, b_tile)   # uses Tensor Cores on Ampere+

    # Write the output tile
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptr + rm[:, None]*stride_cm + rn[None, :]*stride_cn,
             acc.to(tl.float16), mask=c_mask)
```

### Grid launch

```python
grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))  # 2-D grid
_matmul_kernel[grid](A, B, C, M, N, K, ...)
```

### Key concepts

| Concept | Where it appears |
|---------|-----------------|
| 2-D grid | One program per `(BLOCK_M × BLOCK_N)` output tile |
| K-loop | Iterates the shared dimension in chunks; accumulates partial products |
| `tl.dot` | Warp-level matrix multiply; maps to Tensor Core instructions |
| Pointer arithmetic | `ptr + row[:, None]*stride_row + col[None, :]*stride_col` for 2-D |
| `num_stages` / `num_warps` | Occupancy tuning: pipeline depth and threads per block |
| float32 accumulator | Keeps precision during accumulation; output is cast back to float16 |

---

## 6. Benchmarking Pattern

All three kernels follow the same benchmarking pattern: warm up the GPU to fill caches, then measure wall time over many runs.

```python
# Warm-up (fills GPU caches, JIT-compiles the kernel)
for _ in range(25):
    fn(x)
torch.cuda.synchronize()   # wait for all GPU work to finish

# Timed runs
t0 = time.perf_counter()
for _ in range(100):
    fn(x)
torch.cuda.synchronize()
elapsed_ms = (time.perf_counter() - t0) / 100 * 1e3
```

`torch.cuda.synchronize()` is essential: CUDA operations are asynchronous, so without it the timer measures only kernel *launch* time, not *execution* time.

---

## 7. Learning Progression

```
Lesson 1: relu.py      → grids, program_id, load/store, masks
    ↓
Lesson 2: softmax.py   → reductions (tl.max, tl.sum), 2-D data
    ↓
Lesson 3: matmul.py    → tiled 2-D grids, K-loop, tl.dot, pointer arithmetic
```

Each lesson adds one new concept while reusing everything from the previous lessons. After mastering these three patterns you have the building blocks for implementing FlashAttention, custom layer-norm, fused linear layers, and beyond.
