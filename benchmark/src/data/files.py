"""Reading and writing FASTA and TSV files. Every reader also finds the gzipped copy (`<path>.gz`)."""
import gzip
import hashlib
from pathlib import Path


def tsv_path(path):
    """Return `path`, or `path.gz` if only the compressed copy exists."""
    path = Path(path)
    compressed = Path(str(path) + ".gz")
    if not path.exists() and compressed.exists():
        return compressed
    return path


def open_file(path, mode="rt"):
    """Open a plain or gzipped file for reading."""
    path = tsv_path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (and no {path.name}.gz next to it)")
    return gzip.open(path, mode) if path.suffix == ".gz" else open(path, mode)


def sequence_file(data_dir, name):
    """Path of a sequence file. The benchmarks share data/sequences; the toy data has its own files."""
    own = Path(data_dir) / name
    return own if tsv_path(own).exists() else Path(data_dir).parent / "sequences" / name


def read_fasta(path):
    """Return {sequence id: sequence}. The id is the first word of the header."""
    parts, name = {}, None
    with open_file(path) as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                parts[name] = []
            elif line:
                parts[name].append(line)
    return {name: "".join(lines) for name, lines in parts.items()}


def write_fasta(path, sequences):
    """Write a gzipped FASTA file with one line per sequence, sorted by id."""
    with gzip.open(path, "wt") as handle:
        for name in sorted(sequences):
            handle.write(f">{name}\n{sequences[name]}\n")


def sha256_file(path):
    """SHA-256 of the uncompressed content, so plain and gzipped copies give the same value."""
    digest = hashlib.sha256()
    with open_file(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()
