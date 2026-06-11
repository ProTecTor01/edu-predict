import numpy as np


def entropy(y):
    """Binary entropy for labels in {0,1}."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    probs = np.bincount(y.astype(int), minlength=2) / y.size
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def gini(y):
    """Gini impurity for binary labels."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    probs = np.bincount(y.astype(int), minlength=2) / y.size
    probs = probs[probs > 0]
    return 1.0 - np.sum(probs ** 2)


def information_gain(parent_y, left_y, right_y):
    """Information gain using entropy as impurity measure."""
    parent_weight = len(parent_y)
    if parent_weight == 0:
        return 0.0
    left_weight = len(left_y)
    right_weight = len(right_y)
    return entropy(parent_y) - (
        (left_weight / parent_weight) * entropy(left_y)
        + (right_weight / parent_weight) * entropy(right_y)
    )
