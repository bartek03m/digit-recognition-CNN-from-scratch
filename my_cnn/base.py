"""Base class shared by layers and activations."""

import numpy as np


class Cached:
    """Object that may cache its forward input for the backward pass."""

    input: np.ndarray | None = None

    def clear_cache(self) -> None:
        """Drop the input cached by forward."""
        self.input = None
