"""Evaluate one prediction CSV or summarize five non-overlapping test folds."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import evaluate, summarize_folds
from src.evaluation.plots import plot_curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.predictions) not in (1, 5):
        parser.error("Provide one or five CSV files")
    seen = set()
    frames = []
    for path in args.predictions:
        frame = pd.read_csv(path, dtype={"accession": str})
        if frame.accession.isna().any() or frame.accession.duplicated().any() or seen.intersection(frame.accession):
            parser.error(f"Missing or repeated accession in test data: {path}")
        seen.update(frame.accession)
        frames.append(frame)
    results = [evaluate(frame.label, frame.score) for frame in frames]
    args.output.mkdir(parents=True, exist_ok=False)
    for index, frame in enumerate(frames):
        plot_curves(frame.label, frame.score, args.output / f"curves_{index}.png")
    report = {"folds": [{"prediction_file": str(path), "metrics": metrics}
                        for path, metrics in zip(args.predictions, results)]}
    if len(results) == 5:
        report["summary"] = summarize_folds(results)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
