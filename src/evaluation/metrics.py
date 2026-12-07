"""Evaluate binary TF scores and summarize independent test folds."""
from math import sqrt
from statistics import mean, pstdev
from typing import Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

METRICS = ("mcc", "au_roc", "au_prc", "accuracy", "precision", "recall", "f1")
THRESHOLD = 0.5


def score_arrays(labels: Sequence[int], scores: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Validate labels and finite probability scores without changing their order."""
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=float)
    if y.ndim != 1 or not y.size or y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected matched, nonempty vectors of binary labels and scores")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Scores must be finite probabilities in [0, 1]")
    return y, p


def ratio(numerator: float, denominator: float) -> Optional[float]:
    """Represent an undefined ratio as JSON-compatible None."""
    return numerator / denominator if denominator else None


def evaluate(labels: Sequence[int], scores: Sequence[float]) -> dict:
    """Use Average Precision and the paper's strict score > 0.5 cutoff."""
    y, p = score_arrays(labels, scores)
    matrix = confusion_matrix(y, p > THRESHOLD, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    return {
        "mcc": ratio(tp * tn - fp * fn, sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
        "au_roc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        "au_prc": float(average_precision_score(y, p)) if tp + fn else None,
        "accuracy": (tp + tn) / len(y),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "confusion_matrix": matrix.tolist(),
    }


def summarize_folds(results: Sequence[dict]) -> dict:
    """Compute population SD over defined values and report the count per metric."""
    if len(results) != 5:
        raise ValueError("Expected five test-fold results")
    summary = {}
    for key in METRICS:
        values = [result[key] for result in results if result[key] is not None]
        summary[key] = {"mean": mean(values) if values else None,
                        "std": pstdev(values) if values else None, "defined_folds": len(values)}
    return summary
