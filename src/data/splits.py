"""Stratified CV and validation of externally supplied split manifests."""
from collections import Counter
from typing import Dict, List, Sequence

from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.proteins import Protein, require_clean

Fold = Dict[str, List[str]]


def generate_folds(proteins: Sequence[Protein], seed: int = 42) -> List[Fold]:
    """Match the upstream algorithm with the installed scikit-learn release."""
    require_clean(proteins)
    ids = [item.accession for item in proteins]
    labels = [item.label for item in proteins]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for development, test in splitter.split(ids, labels):
        train, validation = train_test_split(
            development, test_size=0.1, random_state=seed,
            stratify=[labels[index] for index in development],
        )
        folds.append({
            role: [ids[index] for index in indices]
            for role, indices in (("train", train), ("validation", validation), ("test", test))
        })
    validate_folds(proteins, folds)
    return folds


def validate_folds(proteins: Sequence[Protein], folds: Sequence[Fold]) -> None:
    """Require full partitions, both classes in each role, and one test per ID."""
    require_clean(proteins)
    labels = {item.accession: item.label for item in proteins}
    tests: Counter = Counter()
    if len(folds) != 5:
        raise ValueError("Expected five folds")
    for fold in folds:
        if set(fold) != {"train", "validation", "test"}:
            raise ValueError("Expected train, validation and test")
        combined = [accession for part in fold.values() for accession in part]
        if len(combined) != len(labels) or set(combined) != set(labels):
            raise ValueError("Each fold must partition the dataset without overlap")
        for part in fold.values():
            if {labels[accession] for accession in part} != {0, 1}:
                raise ValueError("Each split must contain both classes")
        tests.update(fold["test"])
    if tests != Counter({accession: 1 for accession in labels}):
        raise ValueError("Each protein must appear once in the test sets")
