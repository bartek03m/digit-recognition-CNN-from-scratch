"""Optimizers that update layer weights using the gradients from backpropagation."""

import numpy as np

from .layers import Layer


class SGD:
    """Stochastic gradient descent, w = w - lr * dL/dw."""

    def __init__(self) -> None:
        self.layers: list[Layer] | None = None
        self.learning_rate: np.float32 | None = None

    def lazy_load(self, layers: list[Layer], learning_rate: float) -> None:
        """Connect the optimizer to the model's layers."""
        self.layers = layers
        self.learning_rate = np.float32(learning_rate)

    def update(self) -> None:
        """Update weights and biases of all trainable layers."""
        for layer in self.layers:
            # only layers with weights
            if hasattr(layer, "weight_gradient") and layer.weight_gradient is not None:
                # w = w - lr * dL/dw
                layer.weights -= self.learning_rate * layer.weight_gradient
                layer.biases -= self.learning_rate * layer.bias_gradient


class Momentum:
    """SGD with momentum, v = beta * v + dL/dw, w = w - lr * v."""

    def __init__(self, beta: float = 0.9) -> None:
        self.layers: list[Layer] | None = None
        self.learning_rate: np.float32 | None = None
        self.beta: np.float32 = np.float32(beta)

    def lazy_load(self, layers: list[Layer], learning_rate: float) -> None:
        """Connect the optimizer to the model's layers."""
        self.layers = layers
        self.learning_rate = np.float32(learning_rate)

    def update(self) -> None:
        """Update weights and biases using the velocities stored on each layer."""
        for layer in self.layers:
            if hasattr(layer, "weight_gradient") and layer.weight_gradient is not None:
                if not hasattr(layer, "v_w") or layer.v_w is None:
                    layer.v_w = np.zeros_like(layer.weights)
                    layer.v_b = np.zeros_like(layer.biases)

                # v = beta * v + grad
                layer.v_w = self.beta * layer.v_w + layer.weight_gradient
                layer.v_b = self.beta * layer.v_b + layer.bias_gradient

                # w = w - lr * v
                layer.weights -= self.learning_rate * layer.v_w
                layer.biases -= self.learning_rate * layer.v_b


def get_optimizer(name: str) -> "Optimizer":
    """Return an optimizer by name, ValueError if None or unknown."""
    if name is None:
        raise ValueError("Set optimizer")
    name_str = str(name).lower()
    if name_str == "sgd":
        return SGD()
    elif name_str in ("momentum", "sgd_momentum"):
        return Momentum()
    else:
        raise ValueError("Optimizer doesn't exist")


# Any optimizer returned by get_optimizer
Optimizer = SGD | Momentum
