"""Evaluate prediction CSVs and optionally verify them against a split manifest."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.published import read_published_predictions
from src.data.splits import OFFICIAL_MANIFEST, load_manifest
from src.evaluation.metrics import THRESHOLD, evaluate, summarize_folds
from src.evaluation.plots import plot_curves

# Published scores are rounded to four decimal places.
SCORE_TOLERANCE = 0.00005 + 1e-12


def verify_test_labels(actual: dict, expected: dict, fold: int) -> None:
    """Verify exact membership and labels independently of row order."""
    missing = expected.keys() - actual.keys()
    unexpected = actual.keys() - expected.keys()
    wrong = sorted(key for key in actual.keys() & expected.keys() if actual[key] != expected[key])
    if missing or unexpected or wrong:
        raise ValueError(
            f"Fold {fold}: missing IDs {len(missing)} {sorted(missing)[:5]}, "
            f"unexpected IDs {len(unexpected)} {sorted(unexpected)[:5]}, "
            f"wrong labels {len(wrong)} {wrong[:5]}"
        )


def compare_published(frame: pd.DataFrame, reference: dict, fold: int) -> dict:
    """Compare by accession using the published classification and score precision."""
    verify_test_labels(dict(zip(frame.accession, frame.label)), {
        accession: row[0] for accession, row in reference.items()
    }, fold)
    scores = [reference[accession][1] for accession in frame.accession]
    predictions = [reference[accession][2] for accession in frame.accession]
    differences = (frame.score - scores).abs()
    predicted = frame.score.gt(THRESHOLD).astype(int)
    if "prediction" in frame and not frame.prediction.eq(predicted).all():
        raise ValueError(f"Fold {fold}: prediction column disagrees with score threshold")
    return {
        "proteins": len(frame),
        "class_mismatches": int(predicted.ne(predictions).sum()),
        "scores_outside_rounding_tolerance": int(differences.gt(SCORE_TOLERANCE).sum()),
        "max_absolute_score_difference": float(differences.max()),
        "mean_absolute_score_difference": float(differences.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path, help="Verify against a labeled split manifest")
    parser.add_argument("--fold", type=int, choices=range(5), help="Fold index for a single CSV (default 0)")
    parser.add_argument("--published-predictions", type=Path, help="Compare with the authors' TSV")
    args = parser.parse_args()
    if len(args.predictions) not in (1, 5):
        parser.error("Provide one or five CSV files")
    if len(args.predictions) == 5 and args.fold is not None:
        parser.error("Provide the five CSVs in fold order, without --fold")
    fold_numbers = range(5) if len(args.predictions) == 5 else [args.fold or 0]
    manifest_path = args.manifest or (OFFICIAL_MANIFEST if args.published_predictions else None)
    frames, results, entries = [], [], []
    seen = set()
    try:
        manifest = load_manifest(manifest_path) if manifest_path else None
        published = read_published_predictions(args.published_predictions) if args.published_predictions else None
        for fold, path in zip(fold_numbers, args.predictions):
            frame = pd.read_csv(path, dtype={"accession": str})
            if not {"accession", "label", "score"}.issubset(frame.columns):
                raise ValueError(f"Expected accession, label and score columns: {path}")
            if frame.accession.isna().any() or frame.accession.duplicated().any() or seen.intersection(frame.accession):
                raise ValueError(f"Missing or repeated accession in test data: {path}")
            if manifest:
                expected = {key: manifest["labels"][key] for key in manifest["folds"][fold]["test"]}
                verify_test_labels(dict(zip(frame.accession, frame.label)), expected, fold)
            metrics = evaluate(frame.label, frame.score)
            entry = {"fold": fold, "prediction_file": str(path), "metrics": metrics}
            if published:
                entry["published_comparison"] = compare_published(frame, published[fold], fold)
            seen.update(frame.accession)
            frames.append(frame)
            results.append(metrics)
            entries.append(entry)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=False)
    for fold, frame in zip(fold_numbers, frames):
        plot_curves(frame.label, frame.score, args.output / f"curves_{fold}.png")
    report = {"folds": entries}
    if manifest_path:
        report["manifest"] = str(manifest_path)
    if args.published_predictions:
        report["published_predictions"] = str(args.published_predictions)
    if len(results) == 5:
        report["summary"] = summarize_folds(results)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
