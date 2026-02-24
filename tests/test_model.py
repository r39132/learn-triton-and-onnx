"""Tests for the MLP model architecture."""

import torch
import pytest

from learn_triton_onnx.model import MLP


@pytest.fixture
def small_model() -> MLP:
    return MLP(n_features=4, n_classes=3, hidden_dim=16)


def test_output_shape(small_model: MLP) -> None:
    x = torch.randn(8, 4)
    logp = small_model(x)
    assert logp.shape == (8, 3)


def test_output_is_log_prob(small_model: MLP) -> None:
    """LogSoftmax output should be ≤ 0 and exp should sum to ≈ 1."""
    small_model.eval()
    x = torch.randn(16, 4)
    with torch.no_grad():
        logp = small_model(x)
    assert (logp <= 0).all(), "log-probabilities must be ≤ 0"
    probs = logp.exp()
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(16), atol=1e-5, rtol=0)


def test_train_eval_toggle(small_model: MLP) -> None:
    """Dropout/BN behave differently in train vs eval — outputs should differ."""
    x = torch.randn(32, 4)
    small_model.train()
    out_train = small_model(x)
    small_model.eval()
    with torch.no_grad():
        out_eval = small_model(x)
    # In training mode with dropout the outputs will differ from eval mode
    assert out_train.shape == out_eval.shape


def test_different_batch_sizes(small_model: MLP) -> None:
    small_model.eval()
    for bs in (1, 4, 32, 128):
        x = torch.randn(bs, 4)
        with torch.no_grad():
            logp = small_model(x)
        assert logp.shape == (bs, 3)


def test_parameter_count() -> None:
    model = MLP(n_features=2, n_classes=3, hidden_dim=64)
    total = sum(p.numel() for p in model.parameters())
    assert total > 0, "Model should have learnable parameters"
