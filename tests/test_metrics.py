"""Check metric conventions, undefined cases and exported plots."""
import pytest

from src.evaluation.metrics import evaluate, summarize_folds
from src.evaluation.plots import plot_curves


def test_metrics_use_scores_and_strict_threshold():
    result = evaluate([0, 0, 1, 1], [0.1, 0.6, 0.5, 0.9])
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    for metric in ("accuracy", "precision", "recall", "f1"):
        assert result[metric] == 0.5
    assert result["mcc"] == 0
    assert result["au_roc"] == 0.75
    assert result["au_prc"] == pytest.approx((1 + 2 / 3) / 2)


def test_perfect_classification_with_empty_off_diagonal():
    assert evaluate([0, 1], [0.1, 0.9])["mcc"] == 1


def test_undefined_metrics_and_fold_count():
    negatives = evaluate([0, 0], [0.1, 0.5])
    assert negatives["accuracy"] == 1
    assert all(negatives[key] is None for key in ("mcc", "au_roc", "au_prc", "precision", "recall", "f1"))
    constant = evaluate([0, 1], [0.5, 0.5])
    assert constant["mcc"] is None
    assert constant["f1"] == 0
    assert constant["au_prc"] == 0.5
    perfect = evaluate([0, 1], [0.1, 0.9])
    summary = summarize_folds([negatives, constant, perfect, perfect, perfect])
    assert summary["mcc"] == {"mean": 1, "std": 0, "defined_folds": 3}
    assert summary["au_roc"]["std"] == pytest.approx(0.21650635094610965)
    with pytest.raises(ValueError, match="five"):
        summarize_folds([perfect])


@pytest.mark.parametrize("labels,scores", [([], []), ([2], [0.5]), ([1], [float("nan")]),
                                          ([1], [2]), ([1, 0], [0.5])])
def test_bad_inputs(labels, scores):
    with pytest.raises(ValueError):
        evaluate(labels, scores)


def test_curves_create_png(tmp_path):
    output = tmp_path / "curves.png"
    plot_curves([0, 1], [0.1, 0.8], output)
    assert output.read_bytes().startswith(b"\x89PNG")
