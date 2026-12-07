"""Check that the published fold order and labels survive import."""
from itertools import product

import pytest

from src.data.proteins import Protein
from src.data.published import HEADER, recover_folds
from src.features.structure import UNIT_CELL, pdb_for_dssp


def test_recover_published_test_and_regenerate_development(tmp_path):
    sequences = product("ACDEFGHIKLMNPQRSTVWY", repeat=2)
    proteins = [Protein(f"P{idx:05d}", "".join(next(sequences)), idx % 4 == 0)
                for idx in range(100)]
    released = tmp_path / "predictions.tsv"
    blocks = []
    for fold in range(5):
        rows = [f"Fold {fold}; Time for run: 1", HEADER]
        rows.extend(f"{item.accession}\t0\t0.2\t{int(item.label)}"
                    for item in reversed(proteins[20 * fold:20 * (fold + 1)]))
        blocks.append("\n".join(rows))
    released.write_text("\n\n".join(blocks))
    folds = recover_folds(proteins, released)
    assert folds[0]["test"] == [item.accession for item in reversed(proteins[:20])]
    assert len(folds[0]["validation"]) == 8
    released.write_text(released.read_text().replace("P00000\t0\t0.2\t1", "P00000\t0\t0.2\t0"))
    with pytest.raises(ValueError, match="disagree"):
        recover_folds(proteins, released)


def test_pdb_formatting_preserves_atom_records():
    pdb = "ATOM      1  N   GLY A   1       0.000   0.000   0.000\nEND\n"
    converted = pdb_for_dssp(pdb)
    assert converted.startswith("HEADER")
    assert converted.endswith(UNIT_CELL + pdb)
    assert pdb_for_dssp(converted) == converted
