"""PDB formatting helpers for DSSP smoke checks."""

UNIT_CELL = "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1\n"


def pdb_for_dssp(pdb: str) -> str:
    """Supply records required by DSSP 4 for PDBs without crystallography."""
    if not pdb.startswith("HEADER"):
        pdb = "HEADER    STRUCTURE FOR DSSP\n" + pdb
    lines = pdb.splitlines(keepends=True)
    if any(line.startswith("CRYST1") for line in lines):
        return pdb
    for index, line in enumerate(lines):
        if line.startswith(("MODEL ", "ATOM  ", "HETATM")):
            lines.insert(index, UNIT_CELL)
            return "".join(lines)
    raise ValueError("PDB contains no coordinate records")
