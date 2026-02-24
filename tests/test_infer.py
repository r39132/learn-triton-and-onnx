"""Tests for ONNX Runtime inference helper."""

import numpy as np
import pytest
import torch
import onnxruntime as ort

from learn_triton_onnx.model import MLP
from learn_triton_onnx.infer import _pytorch_accuracy, _ort_accuracy


@pytest.fixture(scope="module")
def tiny_session(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[return]
    """Export a tiny model and return (session, X_test, y_test)."""
    from learn_triton_onnx.data import generate
    from learn_triton_onnx.train import train as _train
    from learn_triton_onnx.export import export

    data_dir = tmp_path_factory.mktemp("data")
    model_dir = tmp_path_factory.mktemp("models")

    generate(n_samples=200, n_features=2, n_classes=3, random_state=7, data_dir=data_dir)
    _train(
        n_features=2, n_classes=3, hidden_dim=16,
        lr=0.05, epochs=5, batch_size=32,
        model_dir=model_dir, patience=5,
    )
    onnx_path = export(n_features=2, n_classes=3, hidden_dim=16, model_dir=model_dir)

    sess = ort.InferenceSession(str(onnx_path))
    X = np.random.randn(30, 2).astype(np.float32)
    y = np.random.randint(0, 3, 30).astype(np.int64)
    return sess, X, y


def test_ort_accuracy_in_range(tiny_session) -> None:  # type: ignore[no-untyped-def]
    sess, X, y = tiny_session
    acc = _ort_accuracy(sess, X, y)
    assert 0.0 <= acc <= 1.0


def test_pytorch_accuracy_in_range(tiny_session) -> None:  # type: ignore[no-untyped-def]
    sess, X, y = tiny_session
    model_dir = pytest.TempPathFactory  # not used here; re-build model
    pt_model = MLP(n_features=2, n_classes=3, hidden_dim=16)
    pt_model.eval()
    acc = _pytorch_accuracy(pt_model, X, y)
    assert 0.0 <= acc <= 1.0
