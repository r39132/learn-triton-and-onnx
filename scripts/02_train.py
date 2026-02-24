#!/usr/bin/env python
"""Script 02 — Train the MLP classifier.

Run:
    make train
  or
    uv run python scripts/02_train.py
"""

from learn_triton_onnx.train import train

if __name__ == "__main__":
    train()
