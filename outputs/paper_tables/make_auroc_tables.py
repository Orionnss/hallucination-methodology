"""Paper AUROC tables (n = 1000, seeds 0-4), one per labelling method, in the layout of the reference
tables tab:auroc-judges-n1000 / tab:auroc-bleurt-n1000 (bead hb-xlg).

Entry = mean ± std (ddof = 1) over the seeds of the per-run score, a cell's mean over its 5 outer folds.
Mean column: the 6 cells are averaged within each seed first, then mean ± std over the seeds. Three
decimals. Bold = best mean per column within each group, compared at 3 decimals (ties all bold).

Usage:
  python make_auroc_tables.py --runs <dir with full_001, full_001_seed1..4> --method exact_match > auroc_exact.tex
  python make_auroc_tables.py --runs <dir> --method judges --check reference.tex   # compare with a reference table
Reads only <run>/[labelsets/<method>/]metrics/<detector>/<generator>/<dataset>.parquet.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

RUNS = ["full_001", "full_001_seed1", "full_001_seed2", "full_001_seed3", "full_001_seed4"]
CELLS = [("gemma-3-12b-it", "triviaqa"), ("gemma-3-12b-it", "nq_open"), ("gemma-3-12b-it", "squad_v2"),
         ("qwen3-14b", "triviaqa"), ("qwen3-14b", "nq_open"), ("qwen3-14b", "squad_v2")]
GROUPS = [
    ("Published methods", [("lapeigvals", "LapEigvals"), ("icr_probe", "ICR Probe"), ("charm", "CHARM"),
                           ("saplma_reimpl", "SAPLMA (reimpl.)")]),
    ("Feature $\\times$ classifier grid, published classifier settings", [
        ("lapeigvals_feat+icr_mlp", "LapEigvals feat.\\ + ICR MLP"), ("lapeigvals_feat+saplma_mlp", "LapEigvals feat.\\ + SAPLMA MLP"),
        ("icr_feat+pca_lr", "ICR feat.\\ + PCA+LR"), ("icr_feat+saplma_mlp", "ICR feat.\\ + SAPLMA MLP"),
        ("hidden_feat+pca_lr", "Hidden feat.\\ + PCA+LR"), ("hidden_feat+icr_mlp", "Hidden feat.\\ + ICR MLP"),
        # TabICL at its defaults (D102): not a tuned variant, so in this group (bead hb-dw0)
        ("lapeigvals_feat+tabicl", "LapEigvals feat.\\ + TabICL"), ("icr_feat+tabicl", "ICR feat.\\ + TabICL"),
        ("hidden_feat+tabicl", "Hidden feat.\\ + TabICL"),
        # TabPFN v2 at its defaults (D103), same setup as TabICL (bead hb-tcp)
        ("lapeigvals_feat+tabpfn", "LapEigvals feat.\\ + TabPFN"), ("icr_feat+tabpfn", "ICR feat.\\ + TabPFN"),
        ("hidden_feat+tabpfn", "Hidden feat.\\ + TabPFN")]),
    ("Feature $\\times$ classifier grid, tuned classifiers", [
        ("lapeigvals_feat+pca_lr+tuned", "LapEigvals feat.\\ + PCA+LR"), ("lapeigvals_feat+icr_mlp+tuned", "LapEigvals feat.\\ + ICR MLP"),
        ("lapeigvals_feat+saplma_mlp+tuned", "LapEigvals feat.\\ + SAPLMA MLP"), ("icr_feat+pca_lr+tuned", "ICR feat.\\ + PCA+LR"),
        ("icr_feat+icr_mlp+tuned", "ICR feat.\\ + ICR MLP"), ("icr_feat+saplma_mlp+tuned", "ICR feat.\\ + SAPLMA MLP"),
        ("charm+tuned", "CHARM"), ("hidden_feat+pca_lr+tuned", "Hidden feat.\\ + PCA+LR"),
        ("hidden_feat+icr_mlp+tuned", "Hidden feat.\\ + ICR MLP"), ("hidden_feat+saplma_mlp+tuned", "Hidden feat.\\ + SAPLMA MLP")]),
]
CAPTIONS = {
    "judges": ("LLM-judge majority-vote labels", "judges"),
    "bleurt": ("BLEURT labels (hallucination if best BLEURT score $<0.5$)", "bleurt"),
    "exact_match": ("exact-match labels (hallucination unless the answer equals a reference answer after SQuAD normalisation)", "exact"),
    "contains": ("containment labels (hallucination unless a normalised reference answer appears in the normalised answer as a run of whole words)", "contains"),
}


def scores(runs: Path, method: str) -> pd.DataFrame:
    """seed, detector, generator, dataset, auroc (mean over the outer folds of that run)."""
    sub = "" if method == "judges" else f"labelsets/{method}/"
    dets = [d for _, rows in GROUPS for d, _ in rows]
    out = []
    for seed, run in enumerate(RUNS):
        for det in dets:
            for g, d in CELLS:
                p = runs / run / sub / "metrics" / det / g / f"{d}.parquet"
                if not p.exists():
                    raise FileNotFoundError(p)
                out.append({"seed": seed, "detector": det, "generator": g, "dataset": d, "auroc": pd.read_parquet(p)["auroc"].mean()})
    return pd.DataFrame(out)


def table(s: pd.DataFrame) -> dict[str, list[tuple[float, float]]]:
    """detector → 7 (mean, std) pairs: the 6 cells then the Mean column."""
    res = {}
    for det, x in s.groupby("detector"):
        cols = [x[(x.generator == g) & (x.dataset == d)]["auroc"] for g, d in CELLS]
        cols.append(x.groupby("seed")["auroc"].mean())  # mean over cells within each seed first
        res[det] = [(c.mean(), c.std(ddof=1)) for c in cols]
    return res


def latex(t: dict, method: str) -> str:
    what, tag = CAPTIONS[method]
    L = ["\\begin{table*}[t]", "  \\centering",
         f"  \\caption{{AUROC of hallucination detectors, {what}, $n=1000$ questions per dataset. Mean $\\pm$ standard deviation "
         "over 5 seeds (0--4); the Mean column averages the six cells within each seed first. TabICL and TabPFN (v2) run at their default settings; "
         "their inputs wider than 256 features are reduced to 256 by PCA fitted on the training fold. Best mean per column within each group in bold.}",
         f"  \\label{{tab:auroc-{tag}-n1000}}", "  \\resizebox{\\textwidth}{!}{%", "    \\begin{tabular}{l ccc ccc c}", "      \\toprule",
         "      & \\multicolumn{3}{c}{Gemma-3-12B-it} & \\multicolumn{3}{c}{Qwen3-14B} & \\\\",
         "      \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "      Detector & TriviaQA & NQ-Open & SQuAD v2 & TriviaQA & NQ-Open & SQuAD v2 & Mean \\\\"]
    for k, (title, rows) in enumerate(GROUPS):
        L += ["      \\midrule", f"      \\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\"]
        best = [max(round(t[d][j][0], 3) for d, _ in rows) for j in range(7)]
        for det, label in rows:
            cells = []
            for j, (m, sd) in enumerate(t[det]):
                e = f"{m:.3f} $\\pm$ {sd:.3f}"
                cells.append(f"\\textbf{{{e}}}" if round(m, 3) == best[j] else e)
            L.append(f"      {label} & " + " & ".join(cells) + " \\\\")
    L += ["      \\bottomrule", "  \\end{tabular}}", "\\end{table*}"]
    return "\n".join(L)


def rows_of(tex: str, label: str) -> list[list[tuple[str, bool]]]:
    """Rows (entry text, bold) of the table with this \\label in a LaTeX file, in order."""
    block = tex[tex.index(f"\\label{{{label}}}"):]
    block = block[: block.index("\\end{table*}")]
    out = []
    for line in block.splitlines():
        ents = re.findall(r"(\\textbf\{)?(\d\.\d{3} \$\\pm\$ \d\.\d{3})", line)
        if ents:
            out.append([(e, bool(b)) for b, e in ents])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--method", choices=list(CAPTIONS), required=True)
    ap.add_argument("--check", type=Path, help="reference LaTeX file containing this method's table: compare every entry")
    a = ap.parse_args()
    tex = latex(table(scores(a.runs, a.method)), a.method)
    if a.check:
        label = f"tab:auroc-{CAPTIONS[a.method][1]}-n1000"
        ref, ours = rows_of(a.check.read_text(), label), rows_of(tex, label)
        diffs = [(i, j, r, o) for i, (rr, oo) in enumerate(zip(ref, ours)) for j, (r, o) in enumerate(zip(rr, oo)) if r != o]
        n = sum(len(r) for r in ref)
        print(f"{label}: {len(ref)} rows, {n} entries; {len(diffs)} differ (value or bold)" + ("" if len(ref) == len(ours) else f"; ROW COUNT {len(ours)} vs {len(ref)}"),
              file=sys.stderr)
        for i, j, r, o in diffs[:20]:
            print(f"  row {i} col {j}: reference {r} / ours {o}", file=sys.stderr)
        sys.exit(1 if diffs or len(ref) != len(ours) else 0)
    print(tex)


if __name__ == "__main__":
    main()
