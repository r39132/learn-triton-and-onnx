"""Tests for ONNX export."""

import numpy as np
import pytest
import torch
import onnx

from learn_triton_onnx.model import MLP
from learn_triton_onnx.export import export


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[return]
    """Train a tiny model and export it; return the ONNX path."""
    import numpy as np
    from learn_triton_onnx.data import generate

    data_dir = tmp_path_factory.mktemp("data")
    model_dir = tmp_path_factory.mktemp("models")

    generate(n_samples=200, n_features=2, n_classes=3, random_state=1, data_dir=data_dir)

    # Train just a couple of steps so the checkpoint exists
    from learn_triton_onnx.train import train as _train
    _train(
        n_features=2,
        n_classes=3,
        hidden_dim=16,
        lr=0.05,
        epochs=5,
        batch_size=32,
        model_dir=model_dir,
        patience=5,
    )

    return export(
        n_features=2,
        n_classes=3,
        hidden_dim=16,
        model_dir=model_dir,
    )


def test_onnx_file_exists(onnx_path) -> None:  # type: ignore[no-untyped-def]
    assert onnx_path.exists()


def test_onnx_valid(onnx_path) -> None:  # type: ignore[no-untyped-def]
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)


def test_onnx_input_output_names(onnx_path) -> None:  # type: ignore[no-untyped-def]
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    assert sess.get_inputs()[0].name == "features"
    assert sess.get_outputs()[0].name == "log_probs"


def test_onnx_output_matches_pytorch(onnx_path, tmp_path_factory: pytest.TempPathFactory) -> None:  # type: ignore[no-untyped-def]
    """ORT and PyTorch should produce the same predictions."""
    import onnxruntime as ort

    model_dir = onnx_path.parent
    pt_model = MLP(n_features=2, n_classes=3, hidden_dim=16)
    pt_model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location="cpu"))
    pt_model.eval()

    x = np.random.randn(10, 2).astype(np.float32)
    with torch.no_grad():
        pt_logp = pt_model(torch.from_numpy(x)).numpy()

    sess = ort.InferenceSession(str(onnx_path))
    ort_logp = sess.run(None, {"features": x})[0]

    np.testing.assert_allclose(pt_logp, ort_logp, atol=1e-4)
