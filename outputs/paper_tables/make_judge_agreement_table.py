"""Judge agreement table (n = 1000, seeds 0-4), in the layout of the paper AUROC tables.

Per generator x dataset, over all generated answers of the cell (whole dataset, no split): Cohen's kappa
of each judge pair and their mean (DECISIONS.md D5: 3 classes CORRECT / INCORRECT / REFUSAL, each pair on
the answers where both votes are valid, i.e. not PARSE_ERROR), and the unanimity rate (share of answers
on which the 3 judges give the same valid label). Entries: mean ± std (ddof = 1) over the seeds; the
Mean column averages the 6 cells within each seed first. The mean pairwise kappa is checked against the
value stored by the aggregate stage (labels/labelling_stats.parquet).

Usage: python make_judge_agreement_table.py --runs <dir with full_001, full_001_seed1..4> > judge_agreement_n1000.tex
Reads <run>/labels/<generator>/<dataset>.parquet (column `votes`, in config judge order),
<run>/labels/labelling_stats.parquet and <run>/provenance/config.resolved.yaml (judge order).
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score

RUNS = ["full_001", "full_001_seed1", "full_001_seed2", "full_001_seed3", "full_001_seed4"]
CELLS = [("gemma-3-12b-it", "triviaqa"), ("gemma-3-12b-it", "nq_open"), ("gemma-3-12b-it", "squad_v2"),
         ("qwen3-14b", "triviaqa"), ("qwen3-14b", "nq_open"), ("qwen3-14b", "squad_v2")]
VALID = ["CORRECT", "INCORRECT", "REFUSAL"]
NAMES = {"qwen3.8-27b": "Qwen3.8-27B", "gemma-4-31b-it": "Gemma-4-31B-it", "gpt-oss-20b": "gpt-oss-20b"}


def kappa(a: list[str], b: list[str]) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if x in VALID and y in VALID]
    xa, xb = zip(*pairs)
    return float(cohen_kappa_score(xa, xb, labels=VALID))


def stats(runs: Path) -> tuple[pd.DataFrame, list[str]]:
    rows, judges = [], None
    for seed, run in enumerate(RUNS):
        js = [j["name"] for j in yaml.safe_load((runs / run / "provenance" / "config.resolved.yaml").read_text())["judges"]]
        assert judges in (None, js), "judge order differs between runs"
        judges = js
        stored = pd.read_parquet(runs / run / "labels" / "labelling_stats.parquet").set_index(["generator", "dataset"])
        for g, d in CELLS:
            v = pd.read_parquet(runs / run / "labels" / g / f"{d}.parquet")["votes"].map(list)
            by = {j: [x[i] for x in v] for i, j in enumerate(js)}
            r = {"seed": seed, "generator": g, "dataset": d, "n": len(v)}
            for a, b in combinations(js, 2):
                r[f"{a}|{b}"] = kappa(by[a], by[b])
            r["mean_kappa"] = float(np.mean([r[f"{a}|{b}"] for a, b in combinations(js, 2)]))
            ref = stored.loc[(g, d), "mean_pairwise_cohen_kappa"]
            assert abs(r["mean_kappa"] - ref) < 1e-9, f"{run} {g}/{d}: {r['mean_kappa']} vs stored {ref}"
            r["unanimous"] = float(np.mean([len(set(x)) == 1 and x[0] in VALID for x in v]))
            rows.append(r)
    return pd.DataFrame(rows), judges


def latex(s: pd.DataFrame, judges: list[str]) -> str:
    pairs = [f"{a}|{b}" for a, b in combinations(judges, 2)]
    lines = [(f"$\\kappa$ {NAMES[a]} / {NAMES[b]}", f"{a}|{b}") for a, b in combinations(judges, 2)]
    lines += [("Mean pairwise $\\kappa$", "mean_kappa"), ("Unanimous (all 3 judges agree)", "unanimous")]
    L = ["\\begin{table*}[t]", "  \\centering",
         "  \\caption{Agreement of the three LLM judges (" + ", ".join(NAMES[j] for j in judges) + ") on all generated answers, "
         "$n=1000$ questions per dataset. Cohen's $\\kappa$ per judge pair over the labels CORRECT / INCORRECT / REFUSAL, on the answers where "
         "both votes are valid; unanimity = share of answers on which all three judges give the same label. Mean $\\pm$ standard deviation "
         "over 5 seeds (0--4); the Mean column averages the six cells within each seed first.}",
         "  \\label{tab:judge-agreement-n1000}", "  \\resizebox{\\textwidth}{!}{%", "    \\begin{tabular}{l ccc ccc c}", "      \\toprule",
         "      & \\multicolumn{3}{c}{Gemma-3-12B-it} & \\multicolumn{3}{c}{Qwen3-14B} & \\\\",
         "      \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "      & TriviaQA & NQ-Open & SQuAD v2 & TriviaQA & NQ-Open & SQuAD v2 & Mean \\\\", "      \\midrule"]
    for k, (label, col) in enumerate(lines):
        if col == "mean_kappa":
            L.append("      \\midrule")
        ents = []
        for g, d in CELLS:
            x = s[(s.generator == g) & (s.dataset == d)][col]
            ents.append(f"{x.mean():.3f} $\\pm$ {x.std(ddof=1):.3f}")
        m = s.groupby("seed")[col].mean()
        ents.append(f"{m.mean():.3f} $\\pm$ {m.std(ddof=1):.3f}")
        L.append(f"      {label} & " + " & ".join(ents) + " \\\\")
    L += ["      \\bottomrule", "  \\end{tabular}}", "\\end{table*}"]
    assert set(pairs) <= set(s.columns)
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    s, judges = stats(ap.parse_args().runs)
    print(latex(s, judges))


if __name__ == "__main__":
    main()
