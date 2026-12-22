"""Loss functions."""

import numpy as np
from numpy.typing import ArrayLike


class CrossEntropy:
    """Cross-entropy loss for one-hot labels and softmax probabilities."""

    def __init__(self) -> None:
        pass

    def forward(self, y_true: ArrayLike, y_pred: ArrayLike) -> np.float32:
        """Return the mean loss over the batch, both inputs (N, classes) -> scalar."""
        y_true = np.asarray(y_true, dtype=np.float32)
        y_pred = np.asarray(y_pred, dtype=np.float32)
        # -sum(y * log(p)), epsilon to avoid log(0)
        total_loss = -np.sum(y_true * np.log(y_pred + np.float32(1e-15)))
        batch_size = y_true.shape[0]
        # average loss over batch
        return np.float32(total_loss / batch_size)

    def backward(
        self, y_true: ArrayLike, y_pred: ArrayLike, batch_size: int
    ) -> np.ndarray:
        """Return the softmax + cross-entropy gradient dL/d(logits), (N, classes)."""
        y_true = np.asarray(y_true, dtype=np.float32)
        y_pred = np.asarray(y_pred, dtype=np.float32)
        # shortcut gradient for softmax + cross-entropy
        return (y_pred - y_true) / np.float32(batch_size)


def get_loss(name: str) -> CrossEntropy:
    """Return a loss by name, ValueError if None or unknown."""
    if name is None:
        raise ValueError("Set loss function")
    elif name.lower() == "crossentropy":
        return CrossEntropy()
    else:
        raise ValueError("Loss function doesn't exist")
