"""Tests for data generation and loading."""

import numpy as np
import pytest

from learn_triton_onnx import config
from learn_triton_onnx.data import generate, load


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[np.ndarray, ...]:
    data_dir = tmp_path_factory.mktemp("data")
    return generate(
        n_samples=300,
        n_features=2,
        n_classes=3,
        random_state=0,
        data_dir=data_dir,
    )


def test_generate_shapes(generated: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, X_val, y_val, X_test, y_test = generated
    assert X_train.shape[1] == 2
    assert X_val.shape[1] == 2
    assert X_test.shape[1] == 2
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)


def test_generate_dtypes(generated: tuple[np.ndarray, ...]) -> None:
    X_train, y_train, *_ = generated
    assert X_train.dtype == np.float32
    assert y_train.dtype == np.int64


def test_generate_class_range(generated: tuple[np.ndarray, ...]) -> None:
    _, y_train, _, y_val, _, y_test = generated
    for y in (y_train, y_val, y_test):
        assert y.min() >= 0
        assert y.max() <= 2


def test_generate_no_data_leakage(generated: tuple[np.ndarray, ...]) -> None:
    """Training mean should be ~0 after StandardScaler; other splits may differ."""
    X_train, *_ = generated
    assert abs(X_train.mean()) < 0.1


def test_load_round_trip(tmp_path_factory: pytest.TempPathFactory) -> None:
    data_dir = tmp_path_factory.mktemp("data2")
    X_gen, y_gen, *_ = generate(n_samples=120, n_features=2, n_classes=2, data_dir=data_dir)
    X_loaded, y_loaded = load("train", data_dir=data_dir)
    np.testing.assert_array_equal(X_gen, X_loaded)
    np.testing.assert_array_equal(y_gen, y_loaded)


def test_load_missing_raises(tmp_path: pytest.TempPath) -> None:  # type: ignore[type-arg]
    with pytest.raises(FileNotFoundError):
        load("train", data_dir=tmp_path)
