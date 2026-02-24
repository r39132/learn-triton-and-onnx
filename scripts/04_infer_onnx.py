#!/usr/bin/env python
"""Script 04 — Run inference with ONNX Runtime and compare to PyTorch.

Run:
    make infer
  or
    uv run python scripts/04_infer_onnx.py
"""

from learn_triton_onnx.infer import compare

if __name__ == "__main__":
    compare()
