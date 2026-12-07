"""Launch upstream StrucTFactor CV with fold-zero and full-precision export options."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Sequence

from scripts.acquire_baseline import COMMIT, SOURCE, verify_checkout

if TYPE_CHECKING:
    import numpy as np
    import torch


def instrument(source: str, single_fold: bool, use_manifest: bool = False) -> str:
    """Add reporting hooks and stop after fold zero when requested."""
    changes = [
        ("        if spatial_file != None:", "        export_split(output_dir, fold, seq_ids, x_train, x_vali, x_test)\n        if spatial_file != None:"),
        ("        contbl = np.add(contbl, evaluate_model", "        export_scores(output_dir, fold, seq_ids[x_test], labels[x_test], scores)\n        contbl = np.add(contbl, evaluate_model"),
    ]
    # Upstream serializes complete model objects to these run-local files.
    for filename in ("basestate_model.pt", "tmp_best_model.pt"):
        call = "torch.load(f'{output_dir}" + filename + "')"
        changes.append((call, call[:-1] + ", weights_only=False)"))
    if use_manifest:
        changes.append(("        export_split(output_dir, fold, seq_ids, x_train, x_vali, x_test)",
                        "        x_train, x_vali, x_test = manifest_indices(seq_ids, fold)\n"
                        "        export_split(output_dir, fold, seq_ids, x_train, x_vali, x_test)"))
    if single_fold:
        changes.append(("    contbl = contbl / k", "        break\n    contbl = contbl / 1"))
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one upstream hook: {old}")
        source = source.replace(old, new)
    return source


def export_split(
    output: str, fold: int, ids: np.ndarray, train: np.ndarray,
    validation: np.ndarray, test: np.ndarray,
) -> None:
    """Capture the actual accession order used by the upstream run."""
    payload = {key: ids[indices].tolist() for key, indices in
               (("train", train), ("validation", validation), ("test", test))}
    (Path(output) / f"split_{fold}.json").write_text(json.dumps(payload, indent=2))


def export_scores(
    output: str, fold: int, ids: np.ndarray, labels: np.ndarray, scores: torch.Tensor,
) -> None:
    """Capture continuous scores before the upstream evaluator rounds them."""
    with (Path(output) / f"predictions_{fold}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["accession", "label", "score", "prediction"])
        for accession, label, score in zip(ids, labels, scores.tolist()):
            writer.writerow([accession, int(label), score, int(score > 0.5)])


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("spatial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--published-predictions", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate the official fold-zero checkpoint")
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--run", action="store_true", help="Start the run after reviewing the plan")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.checkpoint and (args.all_folds or not args.published_predictions):
        parser.error("--checkpoint requires published test membership and fold zero")
    operation = (
        "checkpoint evaluation" if args.checkpoint
        else f"training, {args.epochs} epochs per fold, learning rate 0.001"
    )
    print(f"StrucTFactor {COMMIT}, {'5 folds' if args.all_folds else 'fold 0'}, "
          f"{operation}, {args.device}, batch 128")
    if not args.run:
        return
    import numpy as np
    import torch
    from sklearn import __version__ as sklearn_version
    from src.data.published import recover_folds
    from src.data.proteins import read_fasta, require_clean, statistics

    verify_checkout(SOURCE)
    upstream = (SOURCE / "strucTFactor" / "strucTFactor_CV.py").resolve()
    code = compile(instrument(upstream.read_text(), not args.all_folds, bool(args.published_predictions)),
                   str(upstream), "exec")
    fasta, spatial, output = (path.resolve() for path in (args.fasta, args.spatial, args.output))
    proteins = read_fasta(fasta)
    require_clean(proteins)
    stats = statistics(proteins)
    if (stats["total"], stats["tf"], stats["non_tf"]) != (2540, 635, 1905):
        parser.error("Expected the official D(rl,nr,3) class counts")
    if not spatial.is_file():
        parser.error("Missing spatial TSV")
    manifest = recover_folds(proteins, args.published_predictions) if args.published_predictions else []
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None

    def manifest_indices(ids: Sequence[str], fold: int) -> tuple[np.ndarray, ...]:
        index = {accession: idx for idx, accession in enumerate(ids)}
        return tuple(np.asarray([index[accession] for accession in manifest[fold][role]])
                     for role in ("train", "validation", "test"))

    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(json.dumps({
        "commit": COMMIT, "fasta_sha256": hashlib.sha256(fasta.read_bytes()).hexdigest(),
        "spatial_path": str(args.spatial), "sklearn": sklearn_version, "torch": torch.__version__,
        "epochs": args.epochs, "device": args.device, "folds": 5 if args.all_folds else 1,
        "split_origin": ("published_test_regenerated_train_validation" if manifest else "regenerated_by_upstream"),
        "published_predictions": str(args.published_predictions) if manifest else None,
        "checkpoint": str(args.checkpoint) if checkpoint else None,
    }, indent=2))
    sys.path.insert(0, str(upstream.parent))
    sys.argv = [str(upstream), "-i", str(fasta), "-s", str(spatial), "-sm", "1",
                "-es", "100", "-e", str(args.epochs), "-g", args.device, "-o", str(output) + "/"]
    sys.argv.extend(["-ckpt", str(checkpoint)] if checkpoint else ["-t"])
    os.chdir(output)
    exec(code, {"__name__": "__main__", "__file__": str(upstream),
                "export_split": export_split, "export_scores": export_scores,
                "manifest_indices": manifest_indices})


if __name__ == "__main__":
    main()
