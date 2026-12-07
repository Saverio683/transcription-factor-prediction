"""Exercise data ingestion, partitioning and batching."""
from itertools import product

import pytest

from src.data.loading import ProteinDataset, make_loader
from src.data.proteins import Protein, audit, read_fasta, statistics, write_fasta
from src.data.splits import generate_folds, validate_folds


def test_fasta_roundtrip(tmp_path):
    source = tmp_path / "source.fasta"
    source.write_text(">sp|P12345|ENTRY TF=1\nACD\nEF\n>Q01234 TF=0\nGHIK\n")
    proteins = read_fasta(source)
    assert proteins == [Protein("P12345", "ACDEF", 1), Protein("Q01234", "GHIK", 0)]
    assert not any(audit(proteins).values())
    assert statistics(proteins)["length_median"] == 4.5
    output = tmp_path / "export.fasta"
    write_fasta(proteins, output)
    assert read_fasta(output) == proteins


@pytest.mark.parametrize("annotation", ["", "TF=2", "TF=1 TF=0", "TF=10"])
def test_invalid_labels(tmp_path, annotation):
    source = tmp_path / "invalid.fasta"
    source.write_text(f">P12345 {annotation}\nACD\n")
    with pytest.raises(ValueError, match="TF=0/1"):
        read_fasta(source)


def test_audit_flags_conflicts_without_dropping_rows():
    proteins = [Protein("P12345", "AAA", 1), Protein("P12345", "CCC", 1),
                Protein("Q01234", "AAA", 0), Protein("Q01235", "X" * 1001, 0)]
    issues = audit(proteins)
    assert issues["invalid"] == ["Q01235"]
    assert issues["duplicate_ids"] == ["P12345"]
    assert issues["duplicate_sequences"] == ["P12345,Q01234"]
    assert issues["conflicts"] == ["P12345", "P12345,Q01234"]
    with pytest.raises(ValueError, match="audit"):
        generate_folds(proteins)


def test_folds_match_benchmark_sizes_and_prevent_overlap():
    sequences = product("ACDEFGHIKLMNPQRSTVWY", repeat=3)
    proteins = [Protein(f"P{index:05d}", "".join(next(sequences)), index % 4 == 0)
                for index in range(2540)]
    lookup = {item.accession: item.label for item in proteins}
    folds = generate_folds(proteins)
    assert folds == generate_folds(proteins)
    assert len({accession for fold in folds for accession in fold["test"]}) == 2540
    for fold in folds:
        assert {key: len(value) for key, value in fold.items()} == {
            "train": 1828, "validation": 204, "test": 508,
        }
        assert sum(lookup[accession] for accession in fold["test"]) == 127
    folds[0]["test"][0] = folds[0]["train"][0]
    with pytest.raises(ValueError, match="partition"):
        validate_folds(proteins, folds)


def test_loader_keeps_sequences_and_labels_aligned():
    proteins = [Protein("P12345", "ACDE", 1), Protein("Q01234", "FGH", 0)]
    dataset = ProteinDataset(proteins)
    batch = next(iter(make_loader(dataset, 2)))
    assert batch["ids"] == ["P12345", "Q01234"]
    assert batch["inputs"] == ["ACDE", "FGH"]
    assert batch["labels"].tolist() == [1, 0]
    first = next(iter(make_loader(dataset, 2, shuffle=True, seed=3)))
    second = next(iter(make_loader(dataset, 2, shuffle=True, seed=3)))
    assert first["ids"] == second["ids"]
