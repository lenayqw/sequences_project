"""Top-1 of every method, binned by sketch confidence."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adaptive.calibrate import load_cache  # noqa: E402
from sketch.io_utils import new_out_dir, run_info, write_json  # noqa: E402


def bin_labels(values, tops, edges):
    """Name of the score bin of each task."""
    # Tasks whose sketch top score is 0 get their own bin: the sketch saw nothing in common.
    labels = []
    for value, top in zip(values, tops):
        if not np.isfinite(top) or top <= 0:
            labels.append("uninformative")
        elif len(edges) == 1:
            labels.append("=" + format(edges[0], ".3g"))
        else:
            i = min(max(int(np.searchsorted(edges, value, side="right")) - 1, 0), len(edges) - 2)
            labels.append("[" + format(edges[i], ".3g") + ", " + format(edges[i + 1], ".3g") + "]")
    return np.array(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--feature-run", nargs="+", required=True, help="dna_minhash=dir protein_minhash=dir")
    parser.add_argument("--method-run", nargs="+", required=True, help="method_id=dir")
    parser.add_argument("--bins-from", type=Path, help="confidence_bin_edges.json from the validation run")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.split == "test" and args.bins_from is None:
        parser.error("test must reuse the validation bin edges (--bins-from)")
    out = new_out_dir(args.out)

    feature_runs = dict(item.split("=", 1) for item in args.feature_run)
    method_runs = dict(item.split("=", 1) for item in args.method_run)
    cache = load_cache(args.data, {**method_runs, **feature_runs}, args.split)
    if args.bins_from:
        edges = json.loads(args.bins_from.read_text())
    else:
        edges = {}
        for method_id in feature_runs:
            for kind in ("top", "margin"):
                values = cache[kind][method_id]
                informative = values[np.isfinite(values) & (values > 0)]
                edges[f"{method_id}:{kind}"] = sorted({float(np.percentile(informative, q))
                                                       for q in [0, 20, 40, 60, 80, 100]})

    rows = []
    for feature, feature_edges in edges.items():
        method_id, kind = feature.split(":")
        labels = bin_labels(cache[kind][method_id], cache["top"][method_id], feature_edges)
        order = sorted(set(labels), key=lambda t: (t != "uninformative",
                                                   0.0 if t == "uninformative" else float(t.strip("[=").split(",")[0])))
        for number, label in enumerate(order):
            mask = labels == label
            row = {"split": args.split, "feature": feature, "bin_index": number, "bin": label,
                   "n_tasks": int(mask.sum())}
            for scored in sorted(method_runs):
                row["top1_" + scored] = float(cache["correct"][scored][mask].mean())
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(out / "confidence_bins.tsv", sep="\t", index=False)
    if not args.bins_from:
        (out / "confidence_bin_edges.json").write_text(json.dumps(edges, indent=2))
    info = run_info(args.data)
    info.update({"split": args.split, "feature_runs": feature_runs, "method_runs": method_runs,
                 "bins_from": str(args.bins_from) if args.bins_from else None})
    write_json(out / "run_manifest.json", info)
    print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
