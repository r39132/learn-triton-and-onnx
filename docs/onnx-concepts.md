# ONNX and ONNX Runtime — Core Concepts

ONNX (Open Neural Network Exchange) is an open format for representing machine-learning models. Once a model is expressed as an ONNX graph, it can be executed by any compatible runtime — ONNX Runtime, TensorRT, OpenVINO, CoreML, and others — on any platform, independently of the framework it was trained in.

This document explains the key ideas using the export and inference code in this project as concrete examples.

---

## 1. What is an ONNX Graph?

An ONNX model is a **computation graph**: a directed acyclic graph (DAG) where:

- **Nodes** are operations (MatMul, Add, ReLU, Softmax, …)
- **Edges** are named tensors flowing between nodes
- **Inputs** are named placeholders for runtime data
- **Initializers** are named weight tensors baked into the file
- **Outputs** are the tensors the runtime returns to the caller

```
Input("features")
     │
  [Gemm]  ← Initializer("weight_0"), Initializer("bias_0")
     │
  [BatchNormalization]
     │
  [Relu]
     │
  [Gemm]  ← Initializer("weight_1"), Initializer("bias_1")
     │
     ...
     │
  [LogSoftmax]
     │
Output("log_probs")
```

The graph is serialized using [Protocol Buffers](https://protobuf.dev/), so it is compact and language-agnostic.

---

## 2. Exporting a PyTorch Model

**File:** `src/learn_triton_onnx/export.py`

### How `torch.onnx.export` works

PyTorch traces the model by running a **dummy input** through it in a special recording mode. Every PyTorch operation executed during that forward pass is captured as an ONNX node. The result is written to a `.onnx` file.

```python
import torch, onnx

model.eval()                           # must be in eval mode (no dropout randomness)
dummy = torch.randn(1, n_features)     # defines input shape; batch=1 is enough

torch.onnx.export(
    model,                             # the nn.Module to trace
    dummy,                             # example input (drives tracing)
    "classifier.onnx",                 # output file
    export_params=True,                # embed weights in the file
    opset_version=17,                  # ONNX opset to use (17 = stable, modern)
    do_constant_folding=True,          # pre-compute constant sub-expressions
    input_names=["features"],          # human-readable names for graph inputs
    output_names=["log_probs"],        # human-readable names for graph outputs
    dynamic_axes={
        "features":  {0: "batch_size"},  # dimension 0 can vary at runtime
        "log_probs": {0: "batch_size"},
    },
)
```

### Key parameters explained

| Parameter | Purpose |
|-----------|---------|
| `opset_version` | Each ONNX opset adds or modifies operators. Opset 17 is the stable version that covers all ops used by modern PyTorch layers. |
| `do_constant_folding` | Folds constant sub-expressions at export time — e.g., if two initializer tensors are added together, the result is stored once instead of being recomputed every inference. |
| `dynamic_axes` | By default all dimensions are fixed to the shape of `dummy`. `dynamic_axes` marks specific dimensions as variable, enabling different batch sizes at inference without re-exporting. |
| `export_params=True` | Embeds trained weights as initializers. Set to `False` only if you want a weight-free graph skeleton. |

### Tracing limitation

`torch.onnx.export` uses **tracing** — it only captures the code path that runs during the forward pass with `dummy`. Python control flow (`if`, `for`, `while`) that depends on the *values* of tensors (not their shapes) may not be captured correctly. Data-independent control flow (e.g., `if self.training:`) is fine because the export is always done in eval mode.

---

## 3. Validating the Graph

After export, always run the checker before deploying:

```python
import onnx

onnx_model = onnx.load("classifier.onnx")
onnx.checker.check_model(onnx_model)   # raises if the graph is malformed
```

The checker verifies:
- All nodes reference valid opset operators
- Tensor shapes are consistent where they can be inferred
- Required attributes (e.g., `axis` for Softmax) are present

If the checker passes, the graph is structurally valid. It does not guarantee numerical correctness — that is what the accuracy comparison in `infer.py` is for.

---

## 4. Inspecting the Graph

You can walk the graph programmatically to understand what was exported:

```python
import onnx

model = onnx.load("classifier.onnx")
graph = model.graph

# Inputs
for inp in graph.input:
    print(inp.name, [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim])

# Nodes
for node in graph.node:
    print(f"{node.op_type:20s}  {list(node.input)} → {list(node.output)}")

# Initializers (weights)
for init in graph.initializer:
    print(f"{init.name:40s}  shape={list(init.dims)}")
```

This is especially useful for debugging shape mismatches or confirming that constant folding collapsed expected nodes.

---

## 5. Running Inference with ONNX Runtime

**File:** `src/learn_triton_onnx/infer.py`

ONNX Runtime (ORT) is a cross-platform inference engine. It JIT-compiles and optimizes the graph on first load, then runs it efficiently on the best available hardware.

### Creating a session

```python
import onnxruntime as ort

sess_opts = ort.SessionOptions()
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    "classifier.onnx",
    sess_options=sess_opts,
)

print(session.get_providers())
# e.g. ['CUDAExecutionProvider', 'CPUExecutionProvider'] on a GPU machine
#      ['CPUExecutionProvider'] on CPU-only
```

ORT picks the best **execution provider** automatically. On a machine with CUDA, it uses the GPU. On Apple Silicon it can use CoreML. On CPU it applies multi-threading and vectorization.

### Running a forward pass

ORT expects **NumPy arrays**, not PyTorch tensors:

```python
import numpy as np

X = np.random.randn(32, 2).astype(np.float32)  # batch of 32, 2 features

input_name  = session.get_inputs()[0].name    # "features"
output_name = session.get_outputs()[0].name   # "log_probs"

[log_probs] = session.run([output_name], {input_name: X})
# log_probs.shape == (32, 3)
```

### Graph optimization levels

| Level | What it does |
|-------|-------------|
| `ORT_DISABLE_ALL` | No optimizations — useful for debugging |
| `ORT_ENABLE_BASIC` | Constant folding, redundant node elimination |
| `ORT_ENABLE_EXTENDED` | Layout/cast optimizations, op fusion |
| `ORT_ENABLE_ALL` | All of the above + hardware-specific (GEMM fusion, quantization) |

In production, always use `ORT_ENABLE_ALL`.

---

## 6. Correctness Check: ORT vs PyTorch

After running inference with both engines, compare their outputs to catch export bugs:

```python
import torch, numpy as np, onnxruntime as ort

# PyTorch
model.eval()
with torch.no_grad():
    pt_out = model(torch.from_numpy(X)).numpy()

# ORT
[ort_out] = session.run(None, {"features": X})

# Numerically close?
np.testing.assert_allclose(pt_out, ort_out, rtol=1e-4, atol=1e-5)
```

Small floating-point differences are expected (different math libraries, operation ordering). A mismatch larger than ~1e-3 usually indicates an unsupported op or a tracing issue.

This project also compares **accuracy** on the held-out test set:

```python
pt_acc  = (pt_out.argmax(1)  == y_test).mean()   # PyTorch accuracy
ort_acc = (ort_out.argmax(1) == y_test).mean()    # ORT accuracy

assert abs(pt_acc - ort_acc) < 1e-3   # should be identical
```

---

## 7. Latency Benchmarking

The benchmark in `infer.py` follows a standard pattern:

```python
import time

# Warm up (lets ORT finish JIT compilation and cache allocation)
for _ in range(10):
    session.run(None, {"features": X})

# Timed loop
t0 = time.perf_counter()
for _ in range(200):
    session.run(None, {"features": X})
ort_ms = (time.perf_counter() - t0) / 200 * 1000

print(f"ORT latency: {ort_ms:.3f} ms")
```

ORT is typically **faster than PyTorch eager mode** for small models because:
1. The graph is compiled and optimized once at session creation.
2. Python overhead per call is much lower (no autograd tape, no dispatch overhead).
3. Graph-level fusions (e.g., Conv+BN+ReLU into a single kernel) reduce kernel launch count.

---

## 8. End-to-End ONNX Workflow

```
1. Train in PyTorch
        ↓
2. torch.onnx.export(model, dummy, "model.onnx", ...)
        ↓
3. onnx.checker.check_model(onnx.load("model.onnx"))
        ↓
4. ort.InferenceSession("model.onnx")
        ↓
5. session.run(None, {"input": X_numpy})
        ↓
6. Compare vs PyTorch output (correctness)
        ↓
7. Benchmark latency (performance)
```

This project exercises every step in that pipeline using the MLP classifier. The same steps apply to any PyTorch model — from a simple linear layer to a production transformer.

---

## 9. ONNX Opsets at a Glance

| Opset | Highlights |
|-------|-----------|
| 11 | Dynamic shapes, Gather/Scatter improvements |
| 13 | `float16` support for more ops |
| 15 | `BatchNorm` training-mode support |
| 17 | `LayerNormalization` as a first-class op (recommended minimum for transformers) |
| 18+ | `GroupNormalization`, `Mish`, extended quantization |

This project exports at opset 17, which covers all ops in the MLP (Gemm, BatchNormalization, Relu, Dropout, LogSoftmax) and is supported by all recent versions of ONNX Runtime (≥ 1.14).
