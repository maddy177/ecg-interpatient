import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.metrics import mean_f1_nsv
from src.model import ECGNetRR


def test_model_output_shape():
    model = ECGNetRR()
    out = model(torch.zeros(8, 1, 200), torch.zeros(8, 4))
    assert out.shape == (8, 5)


def test_perfect_predictions_score_one():
    y = np.array([0, 0, 1, 2, 2])
    assert mean_f1_nsv(y, y) == 1.0


def test_always_n_looks_good_in_accuracy_but_scores_badly():
    y = np.array([0] * 90 + [1] * 5 + [2] * 5)
    pred = np.zeros_like(y)
    assert (pred == y).mean() == 0.9        # accuracy looks great
    assert mean_f1_nsv(y, pred) < 0.4       # but it catches nothing