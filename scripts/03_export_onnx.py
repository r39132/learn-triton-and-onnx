#!/usr/bin/env python
"""Script 03 — Export the trained model to ONNX format.

Run:
    make export
  or
    uv run python scripts/03_export_onnx.py
"""

from learn_triton_onnx.export import export

if __name__ == "__main__":
    export()
