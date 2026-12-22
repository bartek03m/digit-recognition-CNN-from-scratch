"""Network layers with forward and backward passes, images are (N, H, W, C)."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike

from . import activations
from .base import Cached


class Input(Cached):
    """Input layer, passes data through unchanged."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape: tuple[int, ...] = shape

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Return the input as float32, any shape -> same shape."""
        return np.asarray(input, dtype=np.float32)

    def backward(self, upstream_gradient: ArrayLike) -> np.ndarray:
        """Pass the gradient through unchanged, any shape -> same shape."""
        return np.asarray(upstream_gradient, dtype=np.float32)


class Rescaling(Cached):
    """Scales input by a constant factor, e.g. 1 / 255 for pixels."""

    def __init__(self, scale: float) -> None:
        self.scale: float = scale

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Multiply the input by scale, any shape -> same shape."""
        return np.asarray(input, dtype=np.float32) * np.float32(self.scale)

    def backward(self, upstream_gradient: ArrayLike) -> np.ndarray:
        """Multiply the gradient by scale, any shape -> same shape."""
        return np.asarray(upstream_gradient, dtype=np.float32) * np.float32(self.scale)


class Convolution2D(Cached):
    """2D convolution with same-padding, odd kernels only, weights (F, k, k, C), biases (F,)."""

    def __init__(
        self,
        no_of_filters: int,
        kernel_size: int,
        strides: int = 1,
        activation_func: str | None = None,
    ) -> None:
        # an even kernel would need a different padding on each side
        if kernel_size % 2 == 0:
            raise ValueError("Kernel size must be odd")
        self.no_of_filters: int = no_of_filters
        self.kernel_size: int = kernel_size
        self.strides: int = strides
        self.activation_func: activations.Activation = activations.get_activation(
            activation_func
        )
        self.weights: np.ndarray | None = None
        self.biases: np.ndarray | None = None
        self.input: np.ndarray | None = None
        self.weight_gradient: np.ndarray | None = None
        self.bias_gradient: np.ndarray | None = None
        # velocities, used only by the Momentum optimizer
        self.v_w: np.ndarray | None = None
        self.v_b: np.ndarray | None = None
        self.patches: np.ndarray | None = None
        self.output_shape: tuple[int, int] | None = None

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Convolve and apply the activation, (N, H, W, C) -> (N, H_out, W_out, F)."""
        input = np.asarray(input, dtype=np.float32)
        self.input = input
        batch_size, _, _, input_channels = input.shape

        # init weights on first call with He (Kaiming) normal
        if self.weights is None:
            fan_in = self.kernel_size * self.kernel_size * input_channels
            std = np.sqrt(2.0 / fan_in)
            self.weights = np.random.normal(
                0.0,
                std,
                (
                    self.no_of_filters,
                    self.kernel_size,
                    self.kernel_size,
                    input_channels,
                ),
            ).astype(np.float32)
            self.biases = np.zeros(self.no_of_filters, dtype=np.float32)

        # zero-pad edges so output keeps the same size
        pad = self.kernel_size // 2
        input = np.pad(input, ((0, 0), (pad, pad), (pad, pad), (0, 0)))

        # extract all kernel-sized patches
        windows = sliding_window_view(
            input, (self.kernel_size, self.kernel_size), axis=(1, 2)
        )

        # skip windows according to stride
        windows = windows[:, :: self.strides, :: self.strides, :, :, :]

        # rearrange to [N, H_out, W_out, kH, kW, C]
        windows = windows.transpose(0, 1, 2, 4, 5, 3)

        output_height, output_width = windows.shape[1], windows.shape[2]

        # flatten patches into rows: (N*H_out*W_out, kH*kW*C)
        patches = windows.reshape(batch_size * output_height * output_width, -1)
        self.patches = patches
        self.output_shape = (output_height, output_width)
        # flatten filters into rows: (num_filters, kH*kW*C)
        weights_flat = self.weights.reshape(self.no_of_filters, -1)

        # big matrix multiply
        output = patches @ weights_flat.T + self.biases

        # put it back into image shape
        output = output.reshape(
            batch_size, output_height, output_width, self.no_of_filters
        )

        # run through activation
        output = self.activation_func.forward(output)
        return output

    def backward(self, upstream_gradient: ArrayLike) -> np.ndarray:
        """Store dL/dW and dL/db, return dL/dX, (N, H_out, W_out, F) -> (N, H, W, C)."""
        upstream_gradient = np.asarray(upstream_gradient, dtype=np.float32)
        batch_size, input_height, input_width, input_channels = self.input.shape
        # undo activation
        upstream_gradient = upstream_gradient * self.activation_func.backward()

        output_height, output_width = self.output_shape

        # dL/db = sum of gradients over all positions
        self.bias_gradient = np.sum(upstream_gradient, axis=(0, 1, 2))

        # reuse cached patches from forward pass
        patches = self.patches
        upstream_flat = upstream_gradient.reshape(
            batch_size * output_height * output_width, self.no_of_filters
        )

        # dL/dW = gradient^T @ patches
        self.weight_gradient = (upstream_flat.T @ patches).reshape(self.weights.shape)

        # dL/dX - gradient going to the previous layer (col2im via kernel loop)
        weights_flat = self.weights.reshape(self.no_of_filters, -1)
        grad_cols = (upstream_flat @ weights_flat).reshape(
            batch_size,
            output_height,
            output_width,
            self.kernel_size,
            self.kernel_size,
            input_channels,
        )

        pad = self.kernel_size // 2
        padded_h = input_height + 2 * pad
        padded_w = input_width + 2 * pad
        downstream_padded = np.zeros(
            (batch_size, padded_h, padded_w, input_channels), dtype=np.float32
        )

        # scatter patch gradients back using slice-based += (only kernel_size^2 iterations)
        for kh in range(self.kernel_size):
            for kw in range(self.kernel_size):
                downstream_padded[
                    :,
                    kh : kh + output_height * self.strides : self.strides,
                    kw : kw + output_width * self.strides : self.strides,
                    :,
                ] += grad_cols[:, :, :, kh, kw, :]

        # strip padding
        if pad > 0:
            return downstream_padded[:, pad:-pad, pad:-pad, :]
        return downstream_padded

    def clear_cache(self) -> None:
        """Drop cached data, gradients and velocities, keep weights and biases."""
        super().clear_cache()
        self.activation_func.clear_cache()
        self.patches = None
        self.weight_gradient = None
        self.bias_gradient = None
        self.v_w = None
        self.v_b = None


class MaxPooling2D(Cached):
    """2D max pooling with non-overlapping windows."""

    def __init__(self, pool_size: int) -> None:
        self.pool_size: int = pool_size
        self.input: np.ndarray | None = None
        self.max_indices: np.ndarray | None = None
        self.output_shape: tuple[int, int] | None = None

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Take the maximum of every window, (N, H, W, C) -> (N, H_out, W_out, C)."""
        input = np.asarray(input, dtype=np.float32)
        self.input = input
        # split into pool_size x pool_size windows
        windows = sliding_window_view(
            input, (self.pool_size, self.pool_size), axis=(1, 2)
        )

        # non-overlapping - step by pool_size
        windows = windows[:, :: self.pool_size, :: self.pool_size, :, :, :]

        # pick the max from each window
        flat_windows = windows.reshape(*windows.shape[:4], -1)
        self.max_indices = np.argmax(flat_windows, axis=4)  # (N, out_h, out_w, C)
        self.output_shape = (windows.shape[1], windows.shape[2])
        output = np.max(flat_windows, axis=4)
        return output

    def backward(self, upstream_gradient: ArrayLike) -> np.ndarray:
        """Send gradients to the maxima only, (N, H_out, W_out, C) -> (N, H, W, C)."""
        upstream_gradient = np.asarray(upstream_gradient, dtype=np.float32)
        batch_size, _, _, input_channels = self.input.shape
        downstream_gradient = np.zeros_like(self.input)

        output_height, output_width = self.output_shape

        # convert cached flat index back to 2D row/col offset within the pool window
        max_i = self.max_indices // self.pool_size  # row offset
        max_j = self.max_indices % self.pool_size  # col offset

        # build index arrays with broadcasting-friendly shapes
        n_idx = np.arange(batch_size)[:, None, None, None]  # batch axis
        oh_idx = np.arange(output_height)[None, :, None, None]  # output row axis
        ow_idx = np.arange(output_width)[None, None, :, None]  # output col axis
        c_idx = np.arange(input_channels)[None, None, None, :]  # channel axis

        # actual position in the full input
        abs_i = oh_idx * self.pool_size + max_i
        abs_j = ow_idx * self.pool_size + max_j

        # only the max element gets the gradient
        np.add.at(downstream_gradient, (n_idx, abs_i, abs_j, c_idx), upstream_gradient)
        return downstream_gradient

    def clear_cache(self) -> None:
        """Drop data cached by forward."""
        super().clear_cache()
        self.max_indices = None


class Flatten(Cached):
    """Flattens each sample into a 1D vector."""

    def __init__(self) -> None:
        self.input: np.ndarray | None = None

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Flatten every sample into one row, (N, H, W, C) -> (N, H * W * C)."""
        input = np.asarray(input, dtype=np.float32)
        self.input = input
        # squash (H, W, C) into one dimension
        output = input.reshape((input.shape[0], -1))
        return output

    def backward(self, upstream_gradient: ArrayLike) -> np.ndarray:
        """Restore the input shape, (N, H * W * C) -> (N, H, W, C)."""
        # reshape back to (N, H, W, C)
        return np.asarray(upstream_gradient, dtype=np.float32).reshape(self.input.shape)


class Dense(Cached):
    """Fully connected layer, weights (n_inputs, neurons), biases (neurons,)."""

    def __init__(self, neurons: int, activation_func: str | None = None) -> None:
        self.neurons: int = neurons
        self.activation_func: activations.Activation = activations.get_activation(
            activation_func
        )
        self.weights: np.ndarray | None = None
        self.biases: np.ndarray | None = None
        self.input: np.ndarray | None = None
        self.weight_gradient: np.ndarray | None = None
        self.bias_gradient: np.ndarray | None = None
        # velocities, used only by the Momentum optimizer
        self.v_w: np.ndarray | None = None
        self.v_b: np.ndarray | None = None

    def forward(self, input: ArrayLike) -> np.ndarray:
        """Compute activation(x @ W + b), (N, n_inputs) -> (N, neurons)."""
        input = np.asarray(input, dtype=np.float32)
        self.input = input
        n_inputs = input.shape[1]
        # init weights on first call with He (Kaiming) normal
        if self.weights is None:
            std = np.sqrt(2.0 / n_inputs)
            self.weights = np.random.normal(0.0, std, (n_inputs, self.neurons)).astype(
                np.float32
            )
            self.biases = np.zeros(self.neurons, dtype=np.float32)

        # y = x @ W + b
        output = np.dot(input, self.weights) + self.biases
        output = self.activation_func.forward(output)
        return output

    def backward(self, upstream_gradient: ArrayLike) -> np.ndarray:
        """Store dL/dW and dL/db, return dL/dX, (N, neurons) -> (N, n_inputs)."""
        upstream_gradient = np.asarray(upstream_gradient, dtype=np.float32)
        # undo activation
        upstream_gradient = upstream_gradient * self.activation_func.backward()
        # dL/dW
        self.weight_gradient = np.dot(self.input.T, upstream_gradient)
        # dL/db
        self.bias_gradient = np.sum(upstream_gradient, axis=0)
        # dL/dX - pass to prev layer
        downstream_gradient = np.dot(upstream_gradient, self.weights.T)
        return downstream_gradient

    def clear_cache(self) -> None:
        """Drop cached data, gradients and velocities, keep weights and biases."""
        super().clear_cache()
        self.activation_func.clear_cache()
        self.weight_gradient = None
        self.bias_gradient = None
        self.v_w = None
        self.v_b = None


# Any layer that can be added to a Model
Layer = Input | Rescaling | Convolution2D | MaxPooling2D | Flatten | Dense
