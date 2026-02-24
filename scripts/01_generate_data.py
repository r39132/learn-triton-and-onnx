#!/usr/bin/env python
"""Script 01 — Generate dummy training data.

Run:
    make data
  or
    uv run python scripts/01_generate_data.py
"""

from learn_triton_onnx.data import generate

if __name__ == "__main__":
    generate()
