"""Save ROC and precision-recall curves using a headless backend."""
from pathlib import Path
from typing import Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation.metrics import evaluate, score_arrays


def plot_curves(labels: Sequence[int], scores: Sequence[float], output: Path) -> None:
    """Plot each defined curve and mark undefined panels explicitly."""
    y, p = score_arrays(labels, scores)
    metrics = evaluate(labels, scores)
    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    roc, pr = figure.subplots(1, 2)
    if metrics["au_roc"] is not None:
        fpr, tpr, _ = roc_curve(y, p)
        roc.plot(fpr, tpr, label=f'AU-ROC {metrics["au_roc"]:.3f}')
        roc.plot([0, 1], [0, 1], "--", color="gray")
        roc.legend()
    else:
        roc.text(0.5, 0.5, "Undefined", ha="center")
    if metrics["au_prc"] is not None:
        precision, recall, _ = precision_recall_curve(y, p)
        pr.step(recall, precision, where="post", label=f'AP {metrics["au_prc"]:.3f}')
        pr.axhline(y.mean(), linestyle="--", color="gray")
        pr.legend()
    else:
        pr.text(0.5, 0.5, "Undefined", ha="center")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.05))
    pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.05))
    figure.savefig(output, dpi=150)
