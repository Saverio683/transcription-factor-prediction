"""Validate the official dataset and export FASTA, statistics and CV manifests."""
import argparse
import hashlib
import json
from pathlib import Path

from src.data.proteins import audit, read_fasta, statistics, write_fasta
from src.data.published import recover_folds
from src.data.splits import generate_folds, validate_folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("output", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--original-splits", type=Path, help="Verified JSON with folds and source")
    sources.add_argument("--published-predictions", type=Path, help="Original StrucTFactor prediction_result.tsv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    proteins = read_fasta(args.fasta)
    issues = audit(proteins)
    (args.output / "audit.json").write_text(json.dumps(issues, indent=2))
    if any(issues.values()):
        parser.error("Dataset audit failed. See audit.json.")
    stats = statistics(proteins)
    if (stats["total"], stats["tf"], stats["non_tf"]) != (2540, 635, 1905):
        parser.error(f"Unexpected D(rl,nr,3) class counts: {stats}")
    if args.original_splits:
        manifest = json.loads(args.original_splits.read_text())
        if not isinstance(manifest.get("source"), str) or not manifest["source"].strip():
            parser.error("Original split manifest requires a source")
        validate_folds(proteins, manifest["folds"])
        manifest["origin"] = "externally_supplied"
    elif args.published_predictions:
        import sklearn

        manifest = {"origin": "published_test_regenerated_train_validation", "seed": 42,
                    "sklearn": sklearn.__version__, "source": str(args.published_predictions),
                    "source_sha256": hashlib.sha256(args.published_predictions.read_bytes()).hexdigest(),
                    "folds": recover_folds(proteins, args.published_predictions)}
    else:
        import sklearn

        manifest = {"origin": "regenerated", "seed": 42, "sklearn": sklearn.__version__,
                    "folds": generate_folds(proteins)}
    manifest["labels"] = {item.accession: item.label for item in proteins}
    manifest["fasta_sha256"] = hashlib.sha256(args.fasta.read_bytes()).hexdigest()
    write_fasta(proteins, args.output / "dataset.fasta")
    (args.output / "statistics.json").write_text(json.dumps(stats, indent=2))
    (args.output / "splits.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
