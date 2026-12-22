"""Shapes, saving and loading of the whole model."""

from pathlib import Path

import numpy as np
import pytest

from my_cnn import Model, layers

TRAINED_MODEL = Path(__file__).parent.parent / "models" / "custom_cnn.pkl"


def make_model() -> Model:
    """Build a small CNN with every layer type, always with the same weights."""
    np.random.seed(0)
    model = Model()
    model.add(layers.Input((8, 8, 1)))
    model.add(layers.Rescaling(1 / 255))
    model.add(layers.Convolution2D(4, 3, activation_func="relu"))
    model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(6, activation_func="relu"))
    model.add(layers.Dense(3, activation_func="softmax"))
    model.compile(optimizer="momentum", loss="crossentropy", learning_rate=0.01)
    return model


def make_data(samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Return random images (N, 8, 8, 1) and one-hot labels (N, 3)."""
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(samples, 8, 8, 1))
    y = np.eye(3)[rng.integers(0, 3, size=samples)]
    return x, y


# ---------- shapes ----------


@pytest.mark.parametrize("samples", [1, 5])
def test_model_shapes(samples: int) -> None:
    model = make_model()
    x, y = make_data(samples)

    y_pred = model.forward(x)
    assert y_pred.shape == (samples, 3)
    np.testing.assert_allclose(y_pred.sum(axis=1), 1, rtol=1e-5)

    gradient = model.loss.backward(y, y_pred, samples)
    assert gradient.shape == (samples, 3)
    assert model.back_prop(gradient).shape == x.shape


# ---------- batches ----------


@pytest.mark.parametrize("batch_size", [1, 4, 10, 32])  # 4 leaves a smaller last batch
def test_batch_size_does_not_change_results(batch_size: int) -> None:
    model = make_model()
    x, y = make_data(10)
    expected = model.forward(x)

    np.testing.assert_allclose(model.predict(x, batch_size=batch_size), expected, rtol=1e-4)

    loss, accuracy = model.evaluate(x, y, batch_size=batch_size)
    np.testing.assert_allclose(loss, model.loss.forward(y, expected), rtol=1e-4)
    assert accuracy == np.mean(expected.argmax(axis=1) == y.argmax(axis=1))


# ---------- save / load ----------


def test_loaded_model_predicts_the_same(tmp_path: Path) -> None:
    model = make_model()
    x, y = make_data(20)
    model.fit(x, y, epochs=1, batch_size=8)
    expected = model.predict(x)

    model.save(tmp_path / "model.pkl")
    loaded = Model.load(tmp_path / "model.pkl")

    np.testing.assert_array_equal(loaded.predict(x), expected)
    # saving clears the caches, but the saved model must still work
    np.testing.assert_array_equal(model.predict(x), expected)


def test_loaded_model_trains_the_same(tmp_path: Path) -> None:
    model = make_model()
    x, y = make_data(20)
    model.fit(x, y, epochs=1, batch_size=8)
    model.save(tmp_path / "model.pkl")
    loaded = Model.load(tmp_path / "model.pkl")
    before = loaded.predict(x)

    model.fit(x, y, epochs=1, batch_size=8, shuffle=False)
    loaded.fit(x, y, epochs=1, batch_size=8, shuffle=False)

    assert not np.array_equal(loaded.predict(x), before)
    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))


def test_file_size_does_not_depend_on_batch_size(tmp_path: Path) -> None:
    """Data cached from the last batch must not end up in the file."""
    sizes = []
    for samples in (1, 64):
        model = make_model()
        x, y = make_data(samples)
        model.fit(x, y, epochs=1, batch_size=samples)
        path = tmp_path / f"model_{samples}.pkl"
        model.save(path)
        sizes.append(path.stat().st_size)

    assert sizes[0] == sizes[1]


def test_trained_model_from_repo_loads() -> None:
    """Catch changes in my_cnn that break the model used by the desktop app."""
    model = Model.load(TRAINED_MODEL)

    y_pred = model.predict(np.zeros((2, 28, 28, 1)))
    assert y_pred.shape == (2, 10)
    np.testing.assert_allclose(y_pred.sum(axis=1), 1, rtol=1e-5)
