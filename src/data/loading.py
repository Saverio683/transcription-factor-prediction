"""Representation-independent dataset and reproducible batching."""
from typing import Callable, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.proteins import Protein


class ProteinDataset(Dataset):
    """Expose raw records for encoding in a caller-supplied collator."""

    def __init__(self, proteins: Sequence[Protein]) -> None:
        self.proteins = tuple(proteins)

    def __len__(self) -> int:
        return len(self.proteins)

    def __getitem__(self, index: int) -> Protein:
        return self.proteins[index]


def collate_proteins(records: Sequence[Protein]) -> dict:
    """Batch sequences without padding or selecting an encoding."""
    return {
        "ids": [item.accession for item in records],
        "inputs": [item.sequence for item in records],
        "labels": torch.tensor([item.label for item in records], dtype=torch.float32),
    }


def make_loader(
    dataset: ProteinDataset, batch_size: int, *, shuffle: bool = False,
    seed: int = 42, workers: int = 0, collate: Optional[Callable] = None,
) -> DataLoader:
    """Build a loader with independent generator and optional custom collation."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed),
                      collate_fn=collate or collate_proteins)
