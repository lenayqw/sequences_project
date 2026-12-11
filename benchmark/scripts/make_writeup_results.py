#!/usr/bin/env python
"""Make the figures and tables of the write-up, and check the numbers quoted in its text.

  python benchmark/scripts/make_writeup_results.py --out results/check/writeup

Uses the saved results in results/report (made by make_report_tables.py) and the saved protein SW scores.
Writes to --out:
  method_benchmark.pdf   Figure 1: accuracy of SW and MinHash on the random-negative benchmark
  structure.pdf          Figure 2: protein and 3Di sequences compared
  dna_rescue.pdf         Figure 3: queries that only DNA SW ranks correctly
  table1_adaptive.tsv    Table 1: adaptive method and protein SW
  table2_paired.tsv      Table 2: queries ranked correctly by DNA SW, protein SW, both or neither
  numbers.tsv            numbers in the text, as written and as computed here
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/src"))
from evaluation import labels  # noqa: E402
from evaluation.metrics import MACRO, bootstrap, load_benchmark, read_scores  # noqa: E402

WRITEUP_NUMBERS = REPO / "benchmark/configs/writeup_numbers.tsv"
OUTCOMES = ["Both correct", "Only DNA SW correct", "Only protein SW correct", "Neither correct"]
BENCHMARK_TITLES = {"random_6": "Random", "paralog_6": "Paralog-rich"}
MIN_QUERIES = 20  # species pairs with fewer queries are drawn in gray in Figure 3B
LOWEST_MARGIN = -50  # percent; Figure 3C does not show queries below this

STYLE = {  # method: (color, marker, line style)
    "protein_sw": ("#257de0", "o", "-"),
    "dna_sw": ("#f47230", "s", "-"),
    "protein_minhash": ("#f2a600", "v", "--"),
    "dna_minhash": ("#ee7fac", "D", "--"),
    "3di_minhash": ("#008a17", "P", "--"),
    "3di_sw": ("#00b894", "^", "-"),
}
INK, GRAY, SHADE = "#222222", "#9a9a9a", "#eeeeee"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def wilson_interval(n_successes, n_total, z=1.96):
    """95% Wilson confidence interval of a proportion."""
    share = n_successes / n_total
    center = share + z ** 2 / (2 * n_total)
    spread = z * np.sqrt(share * (1 - share) / n_total + z ** 2 / (4 * n_total ** 2))
    scale = 1 + z ** 2 / n_total
    return (center - spread) / scale, (center + spread) / scale


def paired_outcomes(per_task):
    """One row per query: species pair and which of DNA SW and protein SW ranked the ortholog first."""
    correct = per_task.pivot(index="task_id", columns="method_id", values="top1") == 1
    dna, protein = correct.dna_sw, correct.protein_sw
    outcome = np.select([dna & protein, dna, protein], OUTCOMES[:3], default=OUTCOMES[3])
    species_pair = per_task.drop_duplicates("task_id").set_index("task_id").species_pair
    return pd.DataFrame({"species_pair": species_pair.loc[correct.index], "outcome": outcome})


def dna_only_by_species_pair(outcomes):
    """Number and share of queries per species pair that only DNA SW ranked correctly."""
    only_dna = outcomes.outcome == "Only DNA SW correct"
    table = only_dna.groupby(outcomes.species_pair).agg(n_only_dna="sum", n_queries="size")
    table["share"] = table.n_only_dna / table.n_queries
    table["ci_low"], table["ci_high"] = wilson_interval(table.n_only_dna, table.n_queries)
    return table


def score_margins(candidates, scores):
    """(ortholog score - best other score) / ortholog score for every query."""
    scored = candidates.merge(scores[["task_id", "candidate_gene_id", "score"]],
                              on=["task_id", "candidate_gene_id"])
    is_ortholog = scored.is_ortholog == 1
    ortholog_score = scored[is_ortholog].set_index("task_id").score
    best_other_score = scored[~is_ortholog].groupby("task_id").score.max()
    return (ortholog_score - best_other_score) / ortholog_score


def load_results(report):
    """Read the saved tables that the figures and tables are made from."""
    results = {"metrics": pd.read_csv(report / "accuracy.tsv", sep="\t"),
               "adaptive": pd.read_csv(report / "adaptive.tsv", sep="\t")}
    for benchmark in ("random_6", "paralog_6", "random_1000"):
        results[benchmark] = pd.read_csv(report / f"per_query/{benchmark}.tsv.gz", sep="\t")
    for benchmark in ("random_6", "paralog_6"):
        results[f"{benchmark}_outcomes"] = paired_outcomes(results[benchmark])
    results["margins"] = failed_query_margins(results["paralog_6_outcomes"])
    return results


def failed_query_margins(outcomes):
    """Protein SW score margins (in percent) of the paralog-rich queries that protein SW ranks wrongly."""
    candidates, manifest = load_benchmark(REPO / "data/paralog_6", split="test")
    scores = read_scores(REPO / "results/paralog_6/final_runs/alignment-protein_sw-test", manifest["version"])
    margins = 100 * score_margins(candidates, scores)
    failed = outcomes[outcomes.outcome.isin(["Only DNA SW correct", "Neither correct"])]
    return failed.assign(margin=margins.loc[failed.index])


def macro_accuracy(metrics, benchmark):
    """Macro Top-1 and its confidence interval for every method, in percent."""
    rows = metrics[(metrics.benchmark == benchmark) & (metrics.species_pair == MACRO)]
    return 100 * rows.set_index("method_id")[["top1", "top1_ci_low", "top1_ci_high"]]


def matched_accuracy(results):
    """Macro Top-1 with 6 and with 1,000 candidates, on the queries that exist in both benchmarks."""
    matched = results["random_1000"].task_id.str.split("__random__").str[0]
    tables = {}
    for n_candidates, benchmark in ((6, "random_6"), (1000, "random_1000")):
        per_task = results[benchmark]
        per_task = per_task[per_task.task_id.str.split("__random__").str[0].isin(set(matched))]
        accuracy = per_task.groupby(["method_id", "species_pair"]).top1.mean().groupby("method_id").mean()
        intervals, _ = bootstrap(per_task)
        intervals = intervals[intervals.species_pair == MACRO].set_index("method_id")
        tables[n_candidates] = 100 * intervals[["top1_ci_low", "top1_ci_high"]].assign(top1=accuracy)
    return tables


def pair_label(pair):
    """HUMAN_MOUSE -> 'human-mouse'"""
    return "–".join(labels.SPECIES_NAMES[species] for species in pair.split("_"))


def error_bars(rows):
    """Lengths of the error bars below and above the values."""
    return [rows.top1 - rows.top1_ci_low, rows.top1_ci_high - rows.top1]


def plot_species_pairs(ax, metrics, methods):
    """Accuracy of the methods for every species pair, with the macro mean in a shaded column."""
    metrics = metrics[metrics.benchmark == "random_6"]
    groups = [labels.HUMAN_PAIRS, labels.ECOLI_PAIRS, [MACRO]]
    for method in methods:
        color, marker, line = STYLE[method]
        rows = metrics[metrics.method_id == method].set_index("species_pair")
        rows = 100 * rows[["top1", "top1_ci_low", "top1_ci_high"]]
        start = 0
        for group in groups:
            x = np.arange(start, start + len(group))
            ax.errorbar(x, rows.loc[group].top1, yerr=error_bars(rows.loc[group]), color=color, marker=marker,
                        ls=line, ms=4, lw=1.3, elinewidth=0.9,
                        label=labels.METHOD_LABELS[method] if start == 0 else None)
            start += len(group)
    ax.axvspan(len(labels.SPECIES_PAIRS) - 0.5, len(labels.SPECIES_PAIRS) + 0.5, color=SHADE, zorder=0)
    ax.set_xticks(range(len(labels.SPECIES_PAIRS) + 1), [pair_label(pair) for pair in labels.SPECIES_PAIRS] + ["macro mean"],
                  rotation=45, ha="right")
    ax.set_ylabel("Top-1 accuracy (%)")


def figure_method_benchmark(results):
    """Figure 1: SW and MinHash on DNA and protein, random-negative benchmark."""
    methods = ["protein_sw", "dna_sw", "protein_minhash", "dna_minhash"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[3, 1]), sharey=True)
    plot_species_pairs(left, results["metrics"], methods)
    left.set_title("A. 6 candidates, 17,004 queries", loc="left")
    left.set_ylim(0, 103)
    left.legend(loc="lower left")

    accuracy = matched_accuracy(results)
    for method in methods:
        color, marker, line = STYLE[method]
        rows = pd.DataFrame([accuracy[6].loc[method], accuracy[1000].loc[method]])
        right.errorbar([0, 1], rows.top1, yerr=error_bars(rows), color=color, marker=marker, ls=line, ms=4, lw=1.3,
                       elinewidth=0.9)
    right.set_xticks([0, 1], ["6", "1,000"])
    right.set_xlim(-0.3, 1.3)
    right.set_xlabel("candidates per query")
    right.set_title("B. 1,922 matched queries", loc="left")
    fig.tight_layout()
    return fig


def figure_structure(results):
    """Figure 2: protein and 3Di sequences on the random-negative and the paralog-rich benchmark."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[2.4, 1]))
    plot_species_pairs(left, results["metrics"], ["protein_minhash", "3di_minhash"])
    left.set_title("A. Random-negative benchmark", loc="left")
    left.set_ylim(75, 101)
    left.legend(loc="lower left")

    accuracy = macro_accuracy(results["metrics"], "paralog_6")
    for x, method in zip((0, 1, 2.5, 3.5), ("protein_minhash", "3di_minhash", "protein_sw", "3di_sw")):
        row = accuracy.loc[[method]]
        color, marker, _ = STYLE[method]
        right.errorbar(x, row.top1, yerr=error_bars(row), color=color, marker=marker, ms=6, elinewidth=1.3)
        right.text(x + 0.15, row.top1.iloc[0], f"{row.top1.iloc[0]:.1f}", va="center")
    right.set_xticks((0, 1, 2.5, 3.5), ["Protein", "3Di", "Protein", "3Di"])
    right.text(0.5, 98.5, "MinHash", ha="center")
    right.text(3, 98.5, "SW", ha="center")
    right.set_xlim(-0.5, 4.4)
    right.set_ylim(75, 101)
    right.set_ylabel("Top-1 accuracy (%)")
    right.set_title("B. Paralog-rich benchmark", loc="left")
    right.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_dna_only_share(ax, results):
    """Figure 3A: share of queries that only DNA SW ranks correctly, per benchmark."""
    for x, benchmark in enumerate(BENCHMARK_TITLES):
        only_dna = results[f"{benchmark}_outcomes"].outcome == "Only DNA SW correct"
        low, high = wilson_interval(only_dna.sum(), len(only_dna))
        share = only_dna.mean()
        ax.bar(x, 100 * share, color=STYLE["dna_sw"][0], width=0.6)
        ax.errorbar(x, 100 * share, yerr=[[100 * (share - low)], [100 * (high - share)]], color=INK, elinewidth=1)
        ax.text(x, 100 * high + 0.05, f"{only_dna.sum()} of\n{len(only_dna):,}", ha="center", va="bottom")
    ax.set_xticks([0, 1], ["Random", "Paralog-\nrich"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 2.3)
    ax.set_ylabel("only DNA SW correct (%)")
    ax.grid(axis="x", visible=False)


def plot_dna_only_by_pair(ax, outcomes):
    """Figure 3B: the same share for every species pair of the paralog-rich benchmark."""
    table = dna_only_by_species_pair(outcomes).loc[labels.SPECIES_PAIRS]
    for y, row in enumerate(table.itertuples()):
        color = GRAY if row.n_queries < MIN_QUERIES else STYLE["dna_sw"][0]
        ax.errorbar(100 * row.share, y, xerr=[[100 * (row.share - row.ci_low)], [100 * (row.ci_high - row.share)]],
                    color=color, marker="s", ms=4, elinewidth=1)
    ax.set_yticks(range(len(table)), [f"{pair_label(row.Index)} ({row.n_only_dna}/{row.n_queries})"
                                      for row in table.itertuples()])
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 12)
    ax.set_xlabel("only DNA SW correct (%)")  # the interval of the gray pair reaches 49%


def plot_failed_margins(ax, margins):
    """Figure 3C: score margins of the queries that protein SW ranks wrongly."""
    rng = np.random.default_rng(0)  # horizontal jitter, so that points do not overlap
    for x, outcome in enumerate(["Only DNA SW correct", "Neither correct"]):
        rows = margins[margins.outcome == outcome]
        zebrafish = rows.species_pair == "HUMAN_DANRE"
        jitter = x + rng.uniform(-0.22, 0.22, len(rows))
        ax.scatter(jitter[~zebrafish], rows.margin[~zebrafish], s=8, color="#f9b797", lw=0,
                   label="other species pairs" if x == 0 else None)
        ax.scatter(jitter[zebrafish], rows.margin[zebrafish], s=8, color="#b8430c", lw=0,
                   label="human–zebrafish" if x == 0 else None)
        ax.plot([x - 0.3, x + 0.3], [rows.margin.median()] * 2, color=INK, lw=1.6)
    ax.set_xticks([0, 1], ["DNA SW\ncorrect", "DNA SW\nwrong"])
    ax.set_ylim(LOWEST_MARGIN, 2)
    ax.set_ylabel("protein SW margin (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), handletextpad=0.1)
    ax.grid(axis="x", visible=False)


def figure_dna_rescue(results):
    """Figure 3: queries for which DNA SW ranks the ortholog first and protein SW does not."""
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.5), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1.3, 1.2]))
    plot_dna_only_share(axes[0], results)
    plot_dna_only_by_pair(axes[1], results["paralog_6_outcomes"])
    plot_failed_margins(axes[2], results["margins"])
    for ax, title in zip(axes, ("A. Both benchmarks", "B. Paralog-rich, by pair", "C. Protein SW wrong (208)")):
        ax.set_title(title, loc="left")
    return fig


def table_adaptive(adaptive):
    """Table 1: adaptive method compared with protein SW for 100 and 1,000 candidates."""
    rows = adaptive.set_index("benchmark").loc[["random_100", "random_1000"]]
    return pd.DataFrame({
        "Candidates": [100, 1000], "SW (%)": 100 * rows.protein_sw_top1, "Adaptive (%)": 100 * rows.adaptive_top1,
        "Skip SW (%)": 100 * rows.skipped_sw, "Speedup": rows.speedup, "Batched": rows.speedup_batched,
    })


def table_paired(results):
    """Table 2: number of queries per outcome of DNA SW and protein SW."""
    counts = {title: results[f"{benchmark}_outcomes"].outcome.value_counts()
              for benchmark, title in BENCHMARK_TITLES.items()}
    return pd.DataFrame(counts).loc[OUTCOMES].rename_axis("Outcome")


def accuracy_numbers(metrics):
    """Accuracies quoted in section 5.2, in percent."""
    random, paralog = macro_accuracy(metrics, "random_6").top1, macro_accuracy(metrics, "paralog_6").top1
    by_pair = metrics[metrics.benchmark == "random_6"]
    by_pair = 100 * by_pair.pivot(index="species_pair", columns="method_id", values="top1")
    return {
        "protein_minhash_human_ecoli": by_pair.protein_minhash["HUMAN_ECOLI"],
        "protein_minhash_ecoli_metja": by_pair.protein_minhash["ECOLI_METJA"],
        "3di_minhash_lowest_pair": by_pair["3di_minhash"][labels.SPECIES_PAIRS].min(),
        "3di_minhash_gain": random["3di_minhash"] - random["protein_minhash"],
        "protein_sw_random": random["protein_sw"],
        "3di_sw_random": random["3di_sw"],
        "protein_minhash_paralog": paralog["protein_minhash"],
        "3di_minhash_paralog": paralog["3di_minhash"],
        "protein_sw_paralog": paralog["protein_sw"],
        "3di_sw_paralog": paralog["3di_sw"],
    }


def adaptive_numbers(adaptive):
    """Accuracy difference and speedup of the adaptive method quoted in section 5.1."""
    row = adaptive.set_index("benchmark").loc["random_100"]
    return {
        "adaptive_difference_100": 100 * row.diff_top1,
        "adaptive_difference_100_ci_low": 100 * row.diff_ci_low,
        "adaptive_difference_100_ci_high": 100 * row.diff_ci_high,
        "adaptive_batched_speedup_100": row.speedup_batched,
    }


def dna_rescue_numbers(results):
    """Numbers quoted in section 5.3; shares and margins in percent."""
    outcomes, margins = results["paralog_6_outcomes"], results["margins"]
    by_pair = dna_only_by_species_pair(outcomes)
    correct = results["paralog_6"].pivot(index="task_id", columns="method_id", values="top1").drop(columns="adaptive")
    only_dna = margins.outcome == "Only DNA SW correct"
    zebrafish = margins.species_pair == "HUMAN_DANRE"
    return {
        "only_dna_random": (results["random_6_outcomes"].outcome == "Only DNA SW correct").sum(),
        "only_dna_paralog": by_pair.n_only_dna.sum(),
        "only_dna_paralog_share": 100 * (outcomes.outcome == "Only DNA SW correct").mean(),
        "only_dna_zebrafish": by_pair.n_only_dna["HUMAN_DANRE"],
        "only_dna_zebrafish_share": 100 * by_pair.share["HUMAN_DANRE"],
        "only_dna_chicken_share": 100 * by_pair.share["HUMAN_CHICK"],
        "only_dna_mouse_share": 100 * by_pair.share["HUMAN_MOUSE"],
        "protein_sw_failures": len(margins),
        "margin_dna_correct": -margins.margin[only_dna].median(),
        "margin_dna_wrong": -margins.margin[~only_dna].median(),
        "margin_zebrafish": -margins.margin[only_dna & zebrafish].median(),
        "pooled_dna_sw": 100 * correct.dna_sw.mean(),
        "pooled_protein_sw": 100 * correct.protein_sw.mean(),
        "pooled_either_sw": 100 * correct[["dna_sw", "protein_sw"]].max(axis=1).mean(),
        "pooled_any_method": 100 * correct.max(axis=1).mean(),
    }


def check_numbers(results):
    """Compare the numbers in the text with the results, at the precision used in the text."""
    computed = {**adaptive_numbers(results["adaptive"]), **accuracy_numbers(results["metrics"]),
                **dna_rescue_numbers(results)}
    table = pd.read_csv(WRITEUP_NUMBERS, sep="\t", dtype={"writeup": str})
    decimals = table.writeup.str.partition(".")[2].str.len()
    table["computed"] = [f"{computed[name]:.{n}f}" for name, n in zip(table.name, decimals)]
    table["same"] = table.computed.astype(float) == table.writeup.astype(float)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=REPO / "results/report", help="folder with the saved results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        results = load_results(args.report)
    except FileNotFoundError as error:
        sys.exit(f"error: {error}")

    args.out.mkdir(parents=True, exist_ok=True)
    figures = {"method_benchmark": figure_method_benchmark, "structure": figure_structure,
               "dna_rescue": figure_dna_rescue}
    for name, draw in figures.items():
        fig = draw(results)
        fig.savefig(args.out / f"{name}.pdf")
        plt.close(fig)
    adaptive, paired = table_adaptive(results["adaptive"]), table_paired(results)
    adaptive.to_csv(args.out / "table1_adaptive.tsv", sep="\t", index=False, float_format="%.2f")
    paired.to_csv(args.out / "table2_paired.tsv", sep="\t")
    numbers = check_numbers(results)
    numbers.to_csv(args.out / "numbers.tsv", sep="\t", index=False)

    print(f"Table 1\n{adaptive.round(2).to_string(index=False)}\n\nTable 2\n{paired.to_string()}\n")
    print(f"Numbers in the text\n{numbers.drop(columns='meaning').to_string(index=False)}\n")
    print(f"{numbers.same.sum()} of {len(numbers)} numbers are the same. Figures and tables are in {args.out}")


if __name__ == "__main__":
    main()
