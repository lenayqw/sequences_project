#!/usr/bin/env python
"""Step 3: predict 3Di structure strings from protein sequences with ProstT5.

Follows the authors' script predict_3Di_encoderOnly.py (https://github.com/mheinzinger/ProstT5), which is
also the predictor used by Foldseek. A GPU is strongly recommended. Needs requirements-3di.txt and the
small prediction network from the ProstT5 repository:

  mkdir -p tools/prostt5
  curl -L -o tools/prostt5/model.pt https://github.com/mheinzinger/ProstT5/raw/main/cnn_chkpnt/model.pt
  python benchmark/structure_3di/predict_3di.py

The ProstT5 model itself is downloaded from Hugging Face on the first run. Reads data/clean/{SPECIES}.pep.fa
and writes, next to it:
  {SPECIES}.3di.fa         3Di string of every gene, same length as the protein
  {SPECIES}.3di_conf.tsv   mean confidence of every prediction (0-100)
Genes that already have a prediction are skipped, so the script can be restarted.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn
from transformers import T5EncoderModel, T5Tokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/src"))
from data.files import read_fasta, write_fasta  # noqa: E402

CLEAN = REPO / "data/clean"
MODEL_NAME = "Rostlab/ProstT5_fp16"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"  # used for both amino acids and 3Di states; position = output class


class StructureHead(nn.Module):
    """Two convolutions that turn ProstT5 embeddings into one of 20 3Di states per residue."""

    def __init__(self):
        super().__init__()
        # the attribute name and the layer positions must match the published checkpoint
        self.classifier = nn.Sequential(
            nn.Conv2d(1024, 32, kernel_size=(7, 1), padding=(3, 0)),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Conv2d(32, 20, kernel_size=(7, 1), padding=(3, 0)),
        )

    def forward(self, embeddings):
        """(batch, length, 1024) -> (batch, 20, length)"""
        return self.classifier(embeddings.permute(0, 2, 1).unsqueeze(-1)).squeeze(-1)


def load_models(head_path, device):
    """Load the tokenizer, the ProstT5 encoder and the layer that predicts the 3Di letters."""
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
    encoder = T5EncoderModel.from_pretrained(MODEL_NAME).to(device).eval()
    head = StructureHead()
    head.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True)["state_dict"])
    head = head.to(device).eval()
    if device.type == "cuda":
        return tokenizer, encoder.half(), head.half()
    return tokenizer, encoder.float(), head.float()


def make_batches(proteins, max_residues):
    """Group proteins into batches of about max_residues, longest first so memory problems show early."""
    batch, size = [], 0
    for gene, protein in sorted(proteins.items(), key=lambda item: len(item[1]), reverse=True):
        batch.append((gene, "".join(aa if aa in ALPHABET else "X" for aa in protein)))
        size += len(protein)
        if size >= max_residues:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


@torch.no_grad()
def predict_batch(batch, tokenizer, encoder, head, device):
    """Return {gene: (3Di string, mean confidence in percent)}."""
    text = ["<AA2fold> " + " ".join(protein) for _, protein in batch]
    tokens = tokenizer(text, add_special_tokens=True, padding="longest", return_tensors="pt").to(device)
    embeddings = encoder(tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state
    mask = tokens.attention_mask.clone()
    for i, (_, protein) in enumerate(batch):
        mask[i, len(protein) + 1] = 0  # hide the end-of-sequence token
    embeddings = (embeddings * mask.unsqueeze(-1))[:, 1:]  # drop the <AA2fold> token
    probability, state = head(embeddings).float().softmax(dim=1).max(dim=1)
    probability, state = probability.cpu().numpy(), state.cpu().numpy()
    result = {}
    for i, (gene, protein) in enumerate(batch):
        length = len(protein)
        structure = "".join(ALPHABET[c] for c in state[i, :length])
        result[gene] = (structure, int(round(100 * probability[i, :length].mean())))
    return result


def load_previous(structure_file, confidence_file, proteins):
    """Predictions from an earlier run, for genes that are still in the protein file."""
    if not (structure_file.exists() and confidence_file.exists()):
        return {}
    structures = read_fasta(structure_file)
    previous = {}
    for line in confidence_file.read_text().splitlines()[1:]:
        gene, _, confidence = line.split("\t")
        if gene in structures and gene in proteins:
            previous[gene] = (structures[gene], int(confidence))
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--species", nargs="+", help="OMA species codes (default: every data/clean/*.pep.fa)")
    parser.add_argument("--head", type=Path, default=REPO / "tools/prostt5/model.pt",
                        help="prediction network from the ProstT5 repository")
    parser.add_argument("--max-residues", type=int, default=8000, help="residues per batch; lower if out of memory")
    args = parser.parse_args()
    species = args.species or sorted(path.name.split(".")[0] for path in CLEAN.glob("*.pep.fa"))
    if not species:
        sys.exit(f"error: no protein files in {CLEAN}; run fetch_oma.py first")
    if not args.head.exists():
        sys.exit(f"error: {args.head} not found; see --help for the download command")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"running on {device}", flush=True)
    models = load_models(args.head, device)
    for name in species:
        structure_file, confidence_file = CLEAN / f"{name}.3di.fa", CLEAN / f"{name}.3di_conf.tsv"
        proteins = read_fasta(CLEAN / f"{name}.pep.fa")
        predictions = load_previous(structure_file, confidence_file, proteins)
        new = {gene: protein for gene, protein in proteins.items() if gene not in predictions}
        if not new:
            print(f"[{name}] all {len(proteins)} proteins are done", flush=True)
            continue
        start = time.time()
        for batch in make_batches(new, args.max_residues):
            predictions.update(predict_batch(batch, *models, device))
        write_fasta(structure_file, {gene: structure for gene, (structure, _) in predictions.items()})
        with confidence_file.open("w") as handle:
            handle.write("omaid\tlength\tmean_confidence\n")
            for gene in sorted(predictions):
                structure, confidence = predictions[gene]
                handle.write(f"{gene}\t{len(structure)}\t{confidence}\n")
        print(f"[{name}] predicted {len(new)} proteins in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
