"""Extract and validate residue embeddings for a fixed short protein sample."""
import argparse
from pathlib import Path

from src.features.smoke_sample import PROTEINS

MODEL = "biohub/esm2_t6_8M_UR50D"
REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-download", action="store_true", help="Allow a ~31.4 MB weights download")
    args = parser.parse_args()

    import numpy as np
    import torch
    from transformers import EsmModel, EsmTokenizer
    from src.utils.runtime import select_device

    device = select_device(args.device)
    options = dict(revision=REVISION, local_files_only=not args.allow_download)
    tokenizer = EsmTokenizer.from_pretrained(MODEL, **options)
    model = EsmModel.from_pretrained(MODEL, add_pooling_layer=False, use_safetensors=True,
                                     **options).eval().to(device)
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for accession, sequence in PROTEINS.items():
            tokens = tokenizer(sequence, return_tensors="pt", return_special_tokens_mask=True)
            residue_mask = ~tokens.pop("special_tokens_mask")[0].bool().to(device)
            encoded = model(**tokens.to(device)).last_hidden_state[0, residue_mask].cpu().numpy()
            if encoded.shape != (len(sequence), 320) or not np.isfinite(encoded).all():
                raise RuntimeError(f"Invalid embeddings for {accession}: {encoded.shape}")
            np.save(args.output / f"{accession}.npy", encoded, allow_pickle=False)
            print(f"{accession}: {encoded.shape} on {device}")


if __name__ == "__main__":
    main()
