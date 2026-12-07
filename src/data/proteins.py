"""Read and audit the labelled StrucTFactor FASTA format."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from statistics import median
from typing import Dict, Iterable, List, Sequence

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
ACCESSION = re.compile(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})")


@dataclass(frozen=True)
class Protein:
    """One labelled sequence with its UniProt accession."""

    accession: str
    sequence: str
    label: int


def read_fasta(path: Path) -> List[Protein]:
    """Read official plain or UniProt pipe-delimited headers in source order."""
    from Bio import SeqIO

    proteins = []
    with path.open() as handle:
        for record in SeqIO.parse(handle, "fasta"):
            header_id = record.id.split("|")
            accession = header_id[1] if len(header_id) == 3 else record.id
            labels = re.findall(r"(?<!\S)TF=(\S*)", record.description)
            if len(labels) != 1 or labels[0] not in {"0", "1"}:
                raise ValueError(f"{record.id}: expected exactly one TF=0/1 field")
            proteins.append(Protein(accession, str(record.seq), int(labels[0])))
    return proteins


def audit(proteins: Sequence[Protein]) -> Dict[str, List[str]]:
    """Report invalid rows, duplicate IDs and sequences, and label conflicts."""
    by_id = defaultdict(list)
    by_sequence = defaultdict(list)
    issues = dict(invalid=[], duplicate_ids=[], duplicate_sequences=[], conflicts=[])
    if not proteins:
        issues["invalid"].append("Empty dataset")
    for item in proteins:
        if (not ACCESSION.fullmatch(item.accession) or not 1 <= len(item.sequence) <= 1000
                or set(item.sequence) - AMINO_ACIDS or item.label not in (0, 1)):
            issues["invalid"].append(item.accession)
        by_id[item.accession].append(item)
        by_sequence[item.sequence].append(item)
    for accession, records in by_id.items():
        if len(records) > 1:
            issues["duplicate_ids"].append(accession)
        if len(set(records)) > 1:
            issues["conflicts"].append(accession)
    for records in by_sequence.values():
        if len(records) > 1:
            ids = ",".join(item.accession for item in records)
            issues["duplicate_sequences"].append(ids)
            if len({item.label for item in records}) > 1:
                issues["conflicts"].append(ids)
    return issues


def require_clean(proteins: Sequence[Protein]) -> None:
    """Reject ambiguous data before it can enter any split."""
    issues = audit(proteins)
    if any(issues.values()):
        raise ValueError(f"Dataset audit failed: {issues}")


def statistics(proteins: Sequence[Protein]) -> dict:
    """Summarize labels and sequence lengths."""
    lengths = [len(item.sequence) for item in proteins]
    return {
        "total": len(proteins),
        "tf": sum(item.label == 1 for item in proteins),
        "non_tf": sum(item.label == 0 for item in proteins),
        "length_min": min(lengths),
        "length_median": median(lengths),
        "length_max": max(lengths),
        "length_mean": sum(lengths) / len(lengths),
    }


def write_fasta(proteins: Iterable[Protein], path: Path) -> None:
    """Write labelled FASTA while preserving sequence order."""
    with path.open("w") as handle:
        for item in proteins:
            handle.write(f">{item.accession} TF={item.label}\n{item.sequence}\n")
