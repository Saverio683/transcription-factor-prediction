"""Recover the original test membership from author-published prediction tables."""
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence

from sklearn.model_selection import train_test_split

from src.data.proteins import Protein
from src.data.splits import Fold, validate_folds

FOLD_LINE = re.compile(r"Fold (\d+);.*")
HEADER = "sequence_ID\tprediction\tscore\texp_result"


def read_published_predictions(path: Path) -> List[Dict[str, tuple]]:
    """Read label, score and predicted class by fold and accession."""
    folds: Dict[int, Dict[str, tuple]] = {}
    current = None
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line == HEADER:
                continue
            match = FOLD_LINE.fullmatch(line)
            if match:
                fold = int(match[1])
                if fold in folds:
                    raise ValueError(f"Repeated fold {fold}")
                current = folds[fold] = {}
                continue
            fields = line.split("\t")
            if current is None or len(fields) != 4 or fields[0] in current or fields[3] not in {"0", "1"}:
                raise ValueError(f"Invalid published prediction row: {line}")
            accession, predicted, score, label = fields
            probability = float(score)
            if not accession or predicted not in {"0", "1"} or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"Invalid published prediction row: {line}")
            current[accession] = (int(label), probability, int(predicted))
    if set(folds) != set(range(5)):
        raise ValueError("Expected published test folds 0–4")
    return [folds[index] for index in range(5)]


def read_published_tests(path: Path) -> List[Dict[str, int]]:
    """Read test IDs and labels per fold, preserving their published order."""
    return [{accession: row[0] for accession, row in fold.items()}
            for fold in read_published_predictions(path)]


def recover_folds(proteins: Sequence[Protein], path: Path, seed: int = 42) -> List[Fold]:
    """Preserve published test sets and regenerate stratified development splits."""
    labels = {item.accession: item.label for item in proteins}
    folds = []
    for test in read_published_tests(path):
        if any(labels.get(accession) != label for accession, label in test.items()):
            raise ValueError("Published test IDs or labels disagree with FASTA")
        development = [item.accession for item in proteins if item.accession not in test]
        train, validation = train_test_split(
            development, test_size=0.1, random_state=seed,
            stratify=[labels[accession] for accession in development],
        )
        folds.append({"train": train, "validation": validation, "test": list(test)})
    validate_folds(proteins, folds)
    return folds
