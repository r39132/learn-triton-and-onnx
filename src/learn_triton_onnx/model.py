"""Simple Multi-Layer Perceptron for multi-class classification.

Architecture
------------
  Input(n_features) → Linear → BatchNorm → ReLU → Dropout
                    → Linear → BatchNorm → ReLU → Dropout
                    → Linear → LogSoftmax

Teaching notes
--------------
* We use ``nn.Sequential`` to keep the model definition concise.
* ``BatchNorm1d`` stabilises training and speeds convergence.
* ``LogSoftmax`` + ``NLLLoss`` is numerically equivalent to ``CrossEntropyLoss``
  but makes the per-class log-probabilities directly available at inference.
* The same model is exported to ONNX in ``export.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Feedforward MLP classifier."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(n_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Layer 2
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Output
            nn.Linear(hidden_dim, n_classes),
            nn.LogSoftmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # type: ignore[no-any-return]
