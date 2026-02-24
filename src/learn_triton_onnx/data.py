"""Dummy dataset generation for the multi-class classifier.

We use sklearn's ``make_blobs`` to create well-separated Gaussian clusters
so the classifier has a solvable — but non-trivial — task.

Saved artefacts (NumPy .npz):
  data/train.npz  – (X_train, y_train)
  data/val.npz    – (X_val,   y_val)
  data/test.npz   – (X_test,  y_test)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from learn_triton_onnx import config


def generate(
    n_samples: int = config.NUM_SAMPLES,
    n_features: int = config.NUM_FEATURES,
    n_classes: int = config.NUM_CLASSES,
    random_state: int = config.RANDOM_SEED,
    data_dir: Path = config.DATA_DIR,
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
]:
    """Generate, scale, and persist a multi-class blob dataset.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test  (all numpy arrays)
    """
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_classes,
        cluster_std=1.5,
        random_state=random_state,
    )
    y = y.astype(np.int64)

    # Split 70 / 15 / 15
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=random_state, stratify=y_tmp
    )

    # Standardise using training statistics only (no data leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    # Persist to disk
    np.savez(data_dir / "train.npz", X=X_train, y=y_train)
    np.savez(data_dir / "val.npz", X=X_val, y=y_val)
    np.savez(data_dir / "test.npz", X=X_test, y=y_test)

    print(
        f"Dataset saved to {data_dir}  " f"train={len(y_train)} val={len(y_val)} test={len(y_test)}"
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def load(
    split: str = "train", data_dir: Path = config.DATA_DIR
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Load a previously generated split from disk."""
    path = data_dir / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `make data` first.")
    npz = np.load(path)
    return npz["X"], npz["y"]
