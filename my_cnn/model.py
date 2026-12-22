"""Sequential model trained with mini-batch gradient descent."""

import pickle

import numpy as np
from numpy.typing import ArrayLike

from . import losses, optimizers
from .layers import Layer


class Model:
    """Sequential neural network with a Keras-like API."""

    def __init__(self) -> None:
        self.layers: list[Layer] = []
        self.optimizer: optimizers.Optimizer | None = None
        self.loss: losses.CrossEntropy | None = None

    def add(self, layer: Layer) -> None:
        """Append a layer to the end of the model."""
        self.layers.append(layer)

    def compile(self, optimizer: str, loss: str, learning_rate: float = 0.001) -> None:
        """Set the optimizer and loss, ValueError if a name is None or unknown."""
        self.optimizer = optimizers.get_optimizer(optimizer)
        self.optimizer.lazy_load(self.layers, learning_rate)
        self.loss = losses.get_loss(loss)

    def forward(self, X: ArrayLike) -> np.ndarray:
        """Run one forward pass through all layers, (N, H, W, C) -> (N, classes)."""
        # run through all layers
        out = self.layers[0].forward(np.asarray(X, dtype=np.float32))
        for i in range(1, len(self.layers)):
            out = self.layers[i].forward(out)
        return out

    def predict(self, X: ArrayLike, batch_size: int = 32) -> np.ndarray:
        """Predict in batches to limit memory use, (N, H, W, C) -> (N, classes)."""
        X = np.asarray(X, dtype=np.float32)
        outputs = []
        for i in range(0, len(X), batch_size):
            X_batch = X[i : i + batch_size]
            outputs.append(self.forward(X_batch))
        return np.concatenate(outputs)

    def back_prop(self, grad: np.ndarray) -> np.ndarray:
        """Backpropagate dL/d(output) through all layers, (N, classes) -> (N, H, W, C)."""
        for i in range(len(self.layers) - 1, -1, -1):
            grad = self.layers[i].backward(grad)
        return grad

    def save(self, filepath: str = "model.pkl") -> None:
        """Clear cached batch data from the layers and pickle the model."""
        # clear cache before saving to keep file size small
        for layer in self.layers:
            if hasattr(layer, "input"):
                layer.input = None
            if hasattr(layer, "activation_func") and hasattr(
                layer.activation_func, "input"
            ):
                layer.activation_func.input = None
            if hasattr(layer, "weight_gradient"):
                layer.weight_gradient = None
            if hasattr(layer, "bias_gradient"):
                layer.bias_gradient = None
            if hasattr(layer, "v_w"):
                layer.v_w = None
            if hasattr(layer, "v_b"):
                layer.v_b = None
            if hasattr(layer, "patches"):
                layer.patches = None
            if hasattr(layer, "max_indices"):
                layer.max_indices = None
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        print(f"Model saved to: {filepath}")

    @classmethod
    def load(cls, filepath: str = "model.pkl") -> "Model":
        """Load a pickled model, only from files you trust (pickle can run code)."""
        with open(filepath, "rb") as f:
            model = pickle.load(f)
        print(f"Model loaded from: {filepath}")
        return model

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        epochs: int = 3,
        batch_size: int = 32,
        shuffle: bool = True,
        print_every: int = 50,
    ) -> None:
        """Train the model on X (N, H, W, C) and one-hot y (N, classes)."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        samples = X.shape[0]
        total_batches = (samples + batch_size - 1) // batch_size

        for epoch in range(epochs):
            total_loss = 0
            correct_predictions = 0

            # shuffle indices at the start of each epoch
            if shuffle:
                indices = np.random.permutation(samples)
            else:
                indices = np.arange(samples)

            # go through data in batches
            for batch_idx, i in enumerate(range(0, samples, batch_size), 1):
                batch_indices = indices[i : i + batch_size]
                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                # forward
                y_pred = self.forward(X_batch)

                # loss
                loss_val = self.loss.forward(y_batch, y_pred)

                total_loss += loss_val * len(X_batch)

                # count correct
                preds = np.argmax(y_pred, axis=1)
                trues = np.argmax(y_batch, axis=1)
                correct_predictions += np.sum(preds == trues)

                # backward
                start_grad = self.loss.backward(y_batch, y_pred, len(X_batch))

                self.back_prop(start_grad)

                # update weights
                self.optimizer.update()

                # show progress every print_every batches and on the final batch
                if batch_idx % print_every == 0 or batch_idx == total_batches:
                    processed = i + len(X_batch)
                    curr_loss = total_loss / processed
                    curr_acc = correct_predictions / processed
                    print(
                        f"\rEpoch {epoch + 1}/{epochs} | Batch {batch_idx}/{total_batches} | Loss: {curr_loss:.4f} | Acc: {curr_acc:.4f}",
                        end="",
                        flush=True,
                    )

            print()

    def evaluate(
        self, X: ArrayLike, y: ArrayLike, batch_size: int = 32
    ) -> tuple[np.float32, np.float64]:
        """Return (loss, accuracy) for X (N, H, W, C) and one-hot y (N, classes)."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        y_pred = self.predict(X, batch_size)

        loss_val = self.loss.forward(y, y_pred)

        preds = np.argmax(y_pred, axis=1)
        trues = np.argmax(y, axis=1)
        acc = np.sum(preds == trues) / len(y)

        return loss_val, acc
