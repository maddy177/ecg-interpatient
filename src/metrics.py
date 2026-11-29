"""Metrics that don't lie on imbalanced data."""
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.data import CLASS_NAMES


def report(y_true, y_pred, title):
    labels = list(range(len(CLASS_NAMES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    acc = (y_true == y_pred).mean()
    print(f"--- {title} ---   accuracy: {acc:.3f}")
    print(f"{'class':<6}{'precision':>10}{'recall':>9}{'f1':>7}{'beats':>8}")
    for i in labels:
        print(f"{CLASS_NAMES[i]:<6}{p[i]:>10.3f}{r[i]:>9.3f}{f[i]:>7.3f}{s[i]:>8}")


def mean_f1_nsv(y_true, y_pred):
    """Mean F1 over the three classes with enough beats to judge fairly: N, S and V."""
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))