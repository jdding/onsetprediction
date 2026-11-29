"""User-bootstrap AP on fixed scores, including ties and zero-weight users."""
import numpy as np
from sklearn.metrics import average_precision_score

KEYS = ["user_id", "request_time_ms", "label"]
SEEDS = [20261028, 20261029, 20261030]


def prepare(labels, scores):
    order = np.argsort(scores, kind="mergesort")[::-1]
    group_ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(labels) - 1]
    return order, labels[order].astype(float), group_ends


def weighted_ap(prepared, weights):
    order, labels, ends = prepared
    weights = weights[order]
    positives = labels * weights
    if positives.sum() <= 0:
        raise ValueError("Bootstrap draw has no positive targets")
    total = np.cumsum(weights)[ends]
    hits = np.cumsum(positives)[ends]
    precision = np.divide(hits, total, out=np.zeros_like(hits), where=total > 0)
    recall_increments = np.diff(np.r_[0., hits / positives.sum()])
    return float(np.sum(recall_increments * precision))


def self_test():
    labels = np.array([0, 1, 1, 0, 1, 0])
    scores = np.array([.5, .5, .1, .9, .7, .1])
    for weights in ([1, 1, 1, 1, 1, 1], [3, 0, 2, 1, 2, 0], [0, 2, 1, 4, 1, 2]):
        rows = np.repeat(np.arange(len(labels)), weights)
        reference = average_precision_score(labels[rows], scores[rows])
        actual = weighted_ap(prepare(labels, scores), np.array(weights))
        np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)
    print("PASS weighted AP with tied scores and repeated or omitted users")


if __name__ == "__main__":
    self_test()
