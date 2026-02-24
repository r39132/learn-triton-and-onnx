"""Export a trained PyTorch MLP to the ONNX format.

ONNX (Open Neural Network Exchange) is an open standard for representing
machine-learning models.  Once exported, the model can be deployed with
ONNX Runtime, TensorRT, OpenVINO, or any other ONNX-compatible backend —
independently of the original training framework.

Key teaching points
-------------------
1. ``torch.onnx.export`` traces the model by running a *dummy input* through
   it and recording every operation as nodes in an ONNX graph.
2. ``dynamic_axes`` lets batch size vary at runtime without re-exporting.
3. ``opset_version=17`` maps to a modern, stable ONNX opset.
4. ``onnx.checker.check_model`` validates the graph before deployment.
"""

from __future__ import annotations

from pathlib import Path

import torch
import onnx

from learn_triton_onnx import config
from learn_triton_onnx.model import MLP


def export(
    n_features: int = config.NUM_FEATURES,
    n_classes: int = config.NUM_CLASSES,
    hidden_dim: int = config.HIDDEN_DIM,
    model_dir: Path = config.MODEL_DIR,
    opset: int = 17,
) -> Path:
    """Load the best checkpoint and write an ONNX file.

    Returns the path to the saved ``.onnx`` file.
    """
    device = torch.device("cpu")  # Export on CPU for portability

    # ── Load checkpoint ───────────────────────────────────────────────────────
    ckpt = model_dir / "best_model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} not found — run `make train` first.")

    model = MLP(n_features, n_classes, hidden_dim).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    # ── Dummy input (batch=1, features=n_features) ───────────────────────────
    dummy = torch.randn(1, n_features, dtype=torch.float32)

    onnx_path = model_dir / "classifier.onnx"

    # ── Export ────────────────────────────────────────────────────────────────
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,          # Fold constant sub-expressions
        input_names=["features"],
        output_names=["log_probs"],
        dynamic_axes={
            "features": {0: "batch_size"},  # Variable batch dimension
            "log_probs": {0: "batch_size"},
        },
        verbose=False,
    )

    # ── Validate ──────────────────────────────────────────────────────────────
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    size_kb = onnx_path.stat().st_size / 1024
    print(f"ONNX model saved to {onnx_path}  ({size_kb:.1f} KB, opset={opset})")
    return onnx_path
