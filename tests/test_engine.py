import numpy as np
import pytest

pytest.importorskip("torch")

from src.engine import predict, train_model


def test_tiny_training_run_and_prediction_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 200)).astype(np.float32)
    F = rng.normal(size=(64, 4)).astype(np.float32)
    y = rng.integers(0, 5, size=64).astype(np.int64)
    cfg = {"model": {"channels": [4, 8], "dropout": 0.1},
           "train": {"epochs": 1, "batch_size": 16, "lr": 0.001, "weight_decay": 0.0}}
    model = train_model(X, F, y, cfg, seed=0)
    out = predict(model, X, F)
    assert tuple(out.shape) == (64, 5)