"""Output shapes and gradient checks of the layers."""

from collections.abc import Callable

import numpy as np
import pytest

from my_cnn import Model, layers, losses


@pytest.fixture(autouse=True)
def seed() -> None:
    """Fix the seed, because the layers draw their weights from np.random."""
    np.random.seed(0)


@pytest.fixture
def float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run my_cnn in float64, float32 is too coarse for numerical gradients."""
    monkeypatch.setattr(np, "float32", np.float64)


# ---------- shapes ----------


@pytest.mark.parametrize(
    "kernel_size, strides, input_shape, output_shape",
    [
        (1, 1, (2, 8, 8, 3), (2, 8, 8, 4)),
        (3, 1, (2, 8, 8, 3), (2, 8, 8, 4)),
        (5, 1, (2, 8, 8, 3), (2, 8, 8, 4)),
        (3, 1, (2, 8, 6, 3), (2, 8, 6, 4)),  # not square
        (3, 2, (2, 8, 8, 3), (2, 4, 4, 4)),
        (3, 2, (2, 7, 7, 3), (2, 4, 4, 4)),  # stride doesn't divide the input
    ],
)
def test_convolution_shapes(
    kernel_size: int, strides: int, input_shape: tuple[int, ...], output_shape: tuple[int, ...]
) -> None:
    layer = layers.Convolution2D(4, kernel_size, strides=strides, activation_func="relu")

    output = layer.forward(np.random.normal(size=input_shape))
    assert output.shape == output_shape
    assert layer.weights.shape == (4, kernel_size, kernel_size, 3)
    assert layer.biases.shape == (4,)

    assert layer.backward(np.ones(output_shape)).shape == input_shape
    assert layer.weight_gradient.shape == layer.weights.shape
    assert layer.bias_gradient.shape == layer.biases.shape


@pytest.mark.parametrize("kernel_size", [2, 4])
def test_convolution_rejects_even_kernel(kernel_size: int) -> None:
    with pytest.raises(ValueError, match="must be odd"):
        layers.Convolution2D(4, kernel_size)


def test_dense_shapes() -> None:
    layer = layers.Dense(5, activation_func="relu")

    assert layer.forward(np.random.normal(size=(2, 7))).shape == (2, 5)
    assert layer.weights.shape == (7, 5)
    assert layer.biases.shape == (5,)

    assert layer.backward(np.ones((2, 5))).shape == (2, 7)
    assert layer.weight_gradient.shape == layer.weights.shape
    assert layer.bias_gradient.shape == layer.biases.shape


@pytest.mark.parametrize(
    "layer, input_shape, output_shape",
    [
        (layers.Input((8, 8, 3)), (2, 8, 8, 3), (2, 8, 8, 3)),
        (layers.Rescaling(1 / 255), (2, 8, 8, 3), (2, 8, 8, 3)),
        (layers.Flatten(), (2, 8, 6, 3), (2, 144)),
        (layers.MaxPooling2D(2), (2, 8, 6, 3), (2, 4, 3, 3)),
        (layers.MaxPooling2D(2), (2, 7, 7, 3), (2, 3, 3, 3)),  # last row and column are dropped
        (layers.MaxPooling2D(3), (2, 9, 9, 3), (2, 3, 3, 3)),
    ],
)
def test_shapes_without_weights(
    layer: layers.Layer, input_shape: tuple[int, ...], output_shape: tuple[int, ...]
) -> None:
    assert layer.forward(np.random.normal(size=input_shape)).shape == output_shape
    assert layer.backward(np.ones(output_shape)).shape == input_shape


# ---------- gradient checks ----------


def numerical_gradient(loss: Callable[[], float], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Estimate dL/dx with (L(x + eps) - L(x - eps)) / (2 * eps), one element at a time."""
    gradient = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        original = x[i]
        x[i] = original + eps
        loss_plus = loss()
        x[i] = original - eps
        loss_minus = loss()
        x[i] = original
        gradient[i] = (loss_plus - loss_minus) / (2 * eps)
    return gradient


def assert_close(gradient: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(gradient, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "layer, input_shape",
    [
        (layers.Input((4, 4, 2)), (2, 4, 4, 2)),
        (layers.Rescaling(0.5), (2, 4, 4, 2)),
        (layers.Flatten(), (2, 4, 4, 2)),
        (layers.MaxPooling2D(2), (2, 4, 4, 2)),
        (layers.MaxPooling2D(2), (2, 5, 5, 2)),
        (layers.Convolution2D(3, 3), (2, 5, 4, 2)),
        (layers.Convolution2D(3, 3, activation_func="relu"), (2, 5, 4, 2)),
        (layers.Convolution2D(3, 3, strides=2, activation_func="relu"), (2, 5, 5, 2)),
        (layers.Convolution2D(3, 3, strides=2, activation_func="relu"), (2, 6, 6, 2)),
        (layers.Convolution2D(3, 1, activation_func="relu"), (2, 4, 4, 2)),
        (layers.Dense(4), (3, 5)),
        (layers.Dense(4, activation_func="relu"), (3, 5)),
    ],
)
def test_layer_gradients(float64: None, layer: layers.Layer, input_shape: tuple[int, ...]) -> None:
    x = np.random.normal(size=input_shape)
    # L = sum(output * upstream), so dL/d(output) = upstream
    upstream = np.random.normal(size=layer.forward(x).shape)

    def loss() -> float:
        return np.sum(layer.forward(x) * upstream)

    input_gradient = layer.backward(upstream)

    assert_close(input_gradient, numerical_gradient(loss, x))
    if hasattr(layer, "weights"):
        assert_close(layer.weight_gradient, numerical_gradient(loss, layer.weights))
        assert_close(layer.bias_gradient, numerical_gradient(loss, layer.biases))


@pytest.mark.parametrize(
    "layer, input_shape",
    [
        (layers.Convolution2D(3, 3, activation_func="relu"), (2, 4, 4, 2)),
        (layers.Dense(4, activation_func="relu"), (3, 5)),
    ],
)
def test_backward_does_not_change_its_argument(
    layer: layers.Layer, input_shape: tuple[int, ...]
) -> None:
    output = layer.forward(np.random.normal(size=input_shape))
    # float32, because np.asarray copies any other type and would hide the bug
    upstream = np.ones(output.shape, dtype=np.float32)

    layer.backward(upstream)

    np.testing.assert_array_equal(upstream, 1)


def test_full_model_gradients(float64: None) -> None:
    """Check softmax with cross-entropy, their gradient is only correct as a pair."""
    model = Model()
    model.add(layers.Input((6, 6, 1)))
    model.add(layers.Rescaling(0.5))
    model.add(layers.Convolution2D(2, 3, activation_func="relu"))
    model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(5, activation_func="relu"))
    model.add(layers.Dense(3, activation_func="softmax"))
    cross_entropy = losses.CrossEntropy()

    x = np.random.normal(size=(4, 6, 6, 1))
    y = np.eye(3)[[0, 1, 2, 1]]

    def loss() -> float:
        return cross_entropy.forward(y, model.forward(x))

    input_gradient = model.back_prop(cross_entropy.backward(y, model.forward(x), len(x)))

    assert_close(input_gradient, numerical_gradient(loss, x))
    for layer in model.layers:
        if hasattr(layer, "weights"):
            assert_close(layer.weight_gradient, numerical_gradient(loss, layer.weights))
            assert_close(layer.bias_gradient, numerical_gradient(loss, layer.biases))
