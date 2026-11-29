import numpy as np

from src.data import DS1, DS2, make_relative


def test_development_and_test_patients_do_not_overlap():
    assert not set(DS1) & set(DS2)


def test_relative_beats_remove_a_patients_typical_shape():
    X = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [5.0, 5.0]])   # three typical beats, one odd one
    rel = make_relative(X, np.array([7, 7, 7, 7]))
    assert np.allclose(rel[:3], 0)         # typical beats become zero
    assert not np.allclose(rel[3], 0)      # the odd beat stands out


def test_known_limitation_majority_odd_beat_becomes_typical():
    X = np.array([[5.0, 5.0]] * 3 + [[1.0, 2.0]])      # a patient whose MOST beats are the odd type
    rel = make_relative(X, np.array([7, 7, 7, 7]))
    assert np.allclose(rel[:3], 0)                     # the majority shape is erased, like patient 232