"""Activation functions whose backward returns the local derivative."""

import numpy as np
from numpy.typing import ArrayLike

from .base import Cached


class ReLU(Cached):
    """ReLU activation, max(0, x)."""

    def __init__(self) -> None:
        self.input: np.ndarray | None = None

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Replace negative values with zero, any shape -> same shape."""
        input = np.asarray(input, dtype=np.float32)
        self.input = input
        # kill negative values
        return np.maximum(0, input)

    def backward(self) -> np.ndarray:
        """Return 1 where the cached input was positive, else 0, same shape as input."""
        # 1 where positive, 0 otherwise
        return (self.input > 0).astype(np.float32)


class Softmax(Cached):
    """Softmax activation over the last axis."""

    def __init__(self) -> None:
        self.input: np.ndarray | None = None

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Turn logits into probabilities, (N, classes) -> (N, classes)."""
        input = np.asarray(input, dtype=np.float32)
        self.input = input
        # subtract max to prevent overflow
        max_vals = np.max(input, axis=1, keepdims=True)
        exps = np.exp(input - max_vals)
        # normalize so it sums to 1
        return exps / np.sum(exps, axis=1, keepdims=True)

    def backward(self) -> int:
        """Return 1, because CrossEntropy.backward already includes the softmax derivative."""
        return 1


class Linear(Cached):
    """No activation (identity)."""

    def __init__(self) -> None:
        pass

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Return the input as float32, any shape -> same shape."""
        return np.asarray(input, dtype=np.float32)

    def backward(self) -> int:
        """Return 1, the derivative of the identity."""
        return 1


def get_activation(name: str | None) -> "Activation":
    """Return an activation by name, Linear for None, ValueError if unknown."""
    if name is None:
        return Linear()
    if name.lower() == "relu":
        return ReLU()
    if name.lower() == "softmax":
        return Softmax()
    else:
        raise ValueError("Activation function doesn't exist")


# Any activation returned by get_activation
Activation = ReLU | Softmax | Linear
