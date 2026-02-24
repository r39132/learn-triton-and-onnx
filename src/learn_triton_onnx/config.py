"""Configuration loaded from the .env file via python-dotenv."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (two levels up from this file)
_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env")


def _int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


def _path(key: str, default: str) -> Path:
    return _ROOT / os.getenv(key, default)


# ── Data ──────────────────────────────────────────────────────────────────────
NUM_SAMPLES: int = _int("NUM_SAMPLES", 2000)
NUM_FEATURES: int = _int("NUM_FEATURES", 2)
NUM_CLASSES: int = _int("NUM_CLASSES", 3)
RANDOM_SEED: int = _int("RANDOM_SEED", 42)

# ── Training ──────────────────────────────────────────────────────────────────
LEARNING_RATE: float = _float("LEARNING_RATE", 0.01)
NUM_EPOCHS: int = _int("NUM_EPOCHS", 200)
BATCH_SIZE: int = _int("BATCH_SIZE", 64)
HIDDEN_DIM: int = _int("HIDDEN_DIM", 64)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR: Path = _path("DATA_DIR", "data")
MODEL_DIR: Path = _path("MODEL_DIR", "models")

# ── Feature flags ─────────────────────────────────────────────────────────────
ENABLE_TRITON: bool = os.getenv("ENABLE_TRITON", "0") == "1"

# Ensure output directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
