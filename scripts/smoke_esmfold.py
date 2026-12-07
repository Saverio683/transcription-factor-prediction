"""Verify ESMFold PDB output and per-residue DSSP assignments locally."""
import argparse
from pathlib import Path
import shutil

from src.features.smoke_sample import PROTEINS
from src.features.structure import pdb_for_dssp

MODEL = "biohub/esmfold_v1"
REVISION = "75a3841ee059df2bf4d56688166c8fb459ddd97a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dssp", default="mkdssp")
    parser.add_argument("--allow-download", action="store_true", help="Allow an ~8.44 GB weights download")
    args = parser.parse_args()
    if not shutil.which(args.dssp):
        parser.error(f"DSSP executable unavailable: {args.dssp}")

    import csv
    import torch
    from Bio.PDB import DSSP, PDBParser
    from transformers import EsmForProteinFolding
    from src.utils.runtime import select_device

    device = select_device(args.device)
    model = EsmForProteinFolding.from_pretrained(
        MODEL, revision=REVISION, local_files_only=not args.allow_download,
        use_safetensors=False, weights_only=True,
    ).eval().to(device)
    if device.type == "cpu":
        model.esm.float()
    model.trunk.set_chunk_size(32)
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for accession, sequence in PROTEINS.items():
            pdb = args.output / f"{accession}.pdb"
            pdb.write_text(pdb_for_dssp(model.infer_pdb(sequence)))
            parsed = PDBParser(QUIET=True).get_structure(accession, str(pdb))
            assignments = DSSP(parsed[0], str(pdb), dssp=args.dssp, file_type="PDB")
            rows = [(chain, residue[1], assignments[chain, residue][1],
                     assignments[chain, residue][2]) for chain, residue in assignments.keys()]
            if "".join(row[2] for row in rows) != sequence:
                raise RuntimeError(f"DSSP sequence or coverage differs for {accession}")
            with (args.output / f"{accession}.dssp.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["chain", "residue", "amino_acid", "secondary_structure"])
                writer.writerows(rows)
            print(f"{accession}: {len(rows)} DSSP residues on {device}")


if __name__ == "__main__":
    main()
