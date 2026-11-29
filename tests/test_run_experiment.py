import numpy as np

from src.run_experiment import f1_nsv, make_normaliser, summarise


def test_normaliser_centres_the_training_features():
    F_train = np.array([[1.0, 10.0], [3.0, 30.0]], dtype=np.float32)
    norm = make_normaliser(F_train)
    assert np.allclose(norm(F_train).mean(0), 0, atol=1e-4)


def test_always_n_scores_zero_f1_on_s_and_v():
    y = np.array([0] * 90 + [1] * 5 + [2] * 5)
    f1 = f1_nsv(y, np.zeros_like(y))
    assert f1[1] == 0 and f1[2] == 0


def test_summary_has_the_expected_numbers():
    y = np.array([0, 0, 1, 2])
    s = summarise(y, {"perfect": y.copy()})
    assert s["perfect"]["accuracy"] == 1.0
    assert s["perfect"]["mean_f1_nsv"] == 1.0