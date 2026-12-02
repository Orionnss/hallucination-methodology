"""Human annotation of generator answers, then Cohen's κ against every automatic labelling.

Draws a fixed random sample (default 100 answers, n = 1000 run of seed 0), split evenly over the
6 generator × dataset cells, among answers that every labelling labels (judge status kept, non-empty
answer). Shows question, reference answers and model answer, never an automatic label (blind).
The grading rule is the judges' (judge_prompt.txt): CORRECT if the answer matches one of the
references in meaning, INCORRECT if it gives a different or wrong answer. Grade against the
references, like the judges; if a reference itself looks wrong, flag the answer (f) as well.

Progress is saved after every answer: quit at any time and run again to resume. When every answer is
annotated (or with --report), prints κ of the human labels against the judges' plurality, each judge,
BLEURT, containment and exact match, and writes kappa.md + kappa.csv next to the annotations.

    tools/annotate.sh                 # annotate (resumes)
    tools/annotate.sh --report        # κ on what is annotated so far
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import textwrap
from pathlib import Path

# numpy / pandas are imported only where needed: importing them from the venv on Lustre takes
# ~15–40 s, so the annotation loop itself uses the standard library only and starts at once.

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
REPO = Path(__file__).resolve().parents[1]
GENS = ["gemma-3-12b-it", "qwen3-14b"]
DATASETS = ["triviaqa", "nq_open", "squad_v2"]
JUDGES = ["qwen3.8-27b", "gemma-4-31b-it", "gpt-oss-20b"]  # order of the `votes` column (config order)
LABELSETS = [("bleurt", "BLEURT"), ("contains", "Containment"), ("exact_match", "Exact match")]
KEYS = {"c": "CORRECT", "i": "INCORRECT", "r": "REFUSAL", "u": "UNSURE"}
MAX_REFS = 8


# ---------------------------------------------------------------- sample and automatic labels
def automatic_labels(run: Path, g: str, d: str) -> "pd.DataFrame":
    """One row per answer every labelling labels: y of each labelling (1 = hallucination)."""
    import pandas as pd

    j = pd.read_parquet(run / "labels" / g / f"{d}.parquet")
    j = j[(j["status"] == "kept") & ~j["empty_answer"]].set_index("gen_key")
    out = pd.DataFrame({"sample_id": j["sample_id"], "y_judges": j["y"].astype(int)})
    for k, name in enumerate(JUDGES):  # a single judge's vote; REFUSAL or a bad vote → missing
        v = j["votes"].map(lambda vs, k=k: vs[k])
        out[f"y_{name}"] = v.map({"CORRECT": 0, "INCORRECT": 1}).astype("Int8")
    for m, _ in LABELSETS:
        p = run / "labelsets" / m / "labels" / g / f"{d}.parquet"
        if not p.exists():
            continue
        a = pd.read_parquet(p)
        a = a[(a["status"] == "kept") & ~a["empty_answer"]].set_index("gen_key")["y"].astype(int)
        out = out.join(a.rename(f"y_{m}"), how="inner")
    return out


def draw_sample(run: Path, n: int, seed: int) -> list[dict]:
    import numpy as np
    import pandas as pd

    cells = [(g, d) for g in GENS for d in DATASETS]
    per = [n // len(cells) + (i < n % len(cells)) for i in range(len(cells))]
    rng = np.random.default_rng(seed)
    parts = []
    for (g, d), k in zip(cells, per):
        lab = automatic_labels(run, g, d)
        keys = rng.choice(lab.index.to_numpy(), size=k, replace=False)
        gen = pd.read_parquet(run / "generations" / g / d).set_index("key")
        smp = pd.read_parquet(run / "samples" / f"{d}.parquet").set_index("sample_id")
        for key in keys:
            sid = lab.at[key, "sample_id"]
            parts.append({"gen_key": key, "generator": g, "dataset": d, "sample_id": sid,
                          "question": smp.at[sid, "question"],
                          "references": " ‖ ".join(map(str, smp.at[sid, "expected_answer"])),
                          "answer": gen.at[key, "answer_text"], "human": "", "flag": ""})
    return [parts[i] for i in rng.permutation(len(parts))]  # cells interleaved


# ---------------------------------------------------------------- annotation loop
def show(row: dict, i: int, n: int, done: int) -> None:
    w = min(shutil.get_terminal_size((100, 20)).columns, 110) - 4
    refs = row["references"].split(" ‖ ")
    more = f"   (+{len(refs) - MAX_REFS} more)" if len(refs) > MAX_REFS else ""
    print("\n" + "─" * (w + 4))
    print(f" [{i + 1}/{n}]   {done} annotated   {row['dataset']}" + (f"   current: {row['human']}" if row["human"] else "")
          + ("   [flagged: reference looks wrong]" if row["flag"] else ""))
    print("─" * (w + 4))
    print(textwrap.fill(f"QUESTION:   {row['question']}", w, subsequent_indent=" " * 12))
    print(textwrap.fill(f"REFERENCES: " + "  |  ".join(refs[:MAX_REFS]) + more, w, subsequent_indent=" " * 12))
    print()
    print(textwrap.fill(f"ANSWER:     {row['answer']}", w, subsequent_indent=" " * 12))
    print()


HELP = ("  c = correct (matches a reference in meaning)   i = incorrect (different or wrong answer)\n"
        "  r = refusal (declines / does not know)          u = unsure      (r and u are left out of κ)\n"
        "  f = flag / unflag: a reference looks wrong (grade against the references anyway)\n"
        "  b = back    n = next without answering    q = save and quit")


FIELDS = ["gen_key", "generator", "dataset", "sample_id", "question", "references", "answer", "human", "flag"]


def save(rows: list[dict], path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)  # atomic: a crash never leaves a half-written file


def load(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.setdefault("flag", "")
        r["flag"] = r["flag"] or ""
    return rows


def n_done(rows: list[dict]) -> int:
    return sum(bool(r["human"]) for r in rows)


def annotate(df: list[dict], path: Path) -> bool:
    """Returns True when every answer is annotated."""
    print(HELP)
    todo = [i for i, r in enumerate(df) if not r["human"]]
    i = todo[0] if todo else len(df)
    while i < len(df):
        show(df[i], i, len(df), n_done(df))
        try:
            k = input("  [c/i/r/u  f b n q ?] > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            k = "q"
        if k == "q":
            break
        if k in ("?", "h"):
            print(HELP)
        elif k == "f":
            df[i]["flag"] = "" if df[i]["flag"] else "reference_wrong"
            save(df, path)
        elif k == "b":
            i = max(i - 1, 0)
        elif k == "n":
            i += 1
        elif k in KEYS:
            df[i]["human"] = KEYS[k]
            save(df, path)
            i += 1
        else:
            print("  ? unknown key")
        if i >= len(df) and n_done(df) < len(df):  # skipped some: go back to the first one left
            i = next(j for j, r in enumerate(df) if not r["human"])
            print(f"\n  {len(df) - n_done(df)} answers left; back to the first one.")
    save(df, path)
    return n_done(df) == len(df)


# ---------------------------------------------------------------- κ report
def kappa(a: "np.ndarray", b: "np.ndarray") -> float:
    """Cohen's κ of two binary label vectors (same value as sklearn's cohen_kappa_score)."""
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_ci(a: "np.ndarray", b: "np.ndarray", seed: int = 0, n_boot: int = 2000) -> tuple[float, float]:
    """Percentile bootstrap of binary Cohen's κ, vectorised over the resamples."""
    import numpy as np

    idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    A, B = a[idx], b[idx]
    po = (A == B).mean(1)
    pa, pb = A.mean(1), B.mean(1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    with np.errstate(divide="ignore", invalid="ignore"):
        ks = np.where(pe < 1, (po - pe) / (1 - pe), np.nan)  # pe = 1: both constant, κ undefined
    return float(np.nanpercentile(ks, 2.5)), float(np.nanpercentile(ks, 97.5))


def report(rows_in: list[dict], run: Path, out_dir: Path) -> None:
    print("\nComputing κ (loading pandas and the labels takes ~30 s) ...", flush=True)
    import pandas as pd

    df = pd.DataFrame(rows_in, columns=FIELDS).fillna("")
    lab = pd.concat([automatic_labels(run, g, d) for g in GENS for d in DATASETS])
    h = df[df["human"].isin(["CORRECT", "INCORRECT"])].copy()
    h["y_human"] = (h["human"] == "INCORRECT").astype(int)
    h = h.join(lab.drop(columns="sample_id"), on="gen_key")
    methods = [("judges", "LLM judges (plurality)")] + [(j, f"  judge {j}") for j in JUDGES] + \
              [(m, name) for m, name in LABELSETS if f"y_{m}" in h]
    groups = [("all", h)] + [(g, h[h["generator"] == g]) for g in GENS]
    rows = []
    for m, name in methods:
        for gname, x in groups:
            x = x[x[f"y_{m}"].notna()]
            a, b = x["y_human"].to_numpy(int), x[f"y_{m}"].to_numpy(int)
            if len(a) < 2:
                continue
            k = kappa(a, b)
            lo, hi = kappa_ci(a, b)
            rows.append({"method": name.strip(), "generator": gname, "n": len(a), "agreement": float((a == b).mean()),
                         "kappa": k, "ci_low": lo, "ci_high": hi,
                         "human_says_halluc_method_correct": int(((a == 1) & (b == 0)).sum()),
                         "human_says_correct_method_halluc": int(((a == 0) & (b == 1)).sum())})
    r = pd.DataFrame(rows)
    r.to_csv(out_dir / "kappa.csv", index=False)
    left_out = df["human"].isin(["REFUSAL", "UNSURE"]).sum()
    lines = [f"# Human annotation vs automatic labellings ({run.name})", "",
             f"- Annotated: {int((df['human'] != '').sum())} / {len(df)}; in κ: {len(h)} "
             f"(left out: {int(left_out)} refusal/unsure); flagged as reference wrong: {int((df['flag'] != '').sum())}.",
             f"- Human: {int(h['y_human'].sum())} hallucinations, {int((1 - h['y_human']).sum())} correct.",
             "- κ: Cohen's kappa; 95% CI by bootstrap over the annotated answers (2000 resamples).",
             "- Disagreements: H1/M0 = human says hallucination, method says correct; H0/M1 the reverse.", ""]
    for gname, _ in groups:
        x = r[r["generator"] == gname]
        if x.empty:
            continue
        lines += [f"## {gname}", "", "| Method | n | Agreement | κ | 95% CI | H1/M0 | H0/M1 |", "|---|---|---|---|---|---|---|"]
        for _, z in x.iterrows():
            lines.append(f"| {z['method']} | {z['n']} | {100 * z['agreement']:.0f}% | **{z['kappa']:.2f}** | "
                         f"[{z['ci_low']:.2f}, {z['ci_high']:.2f}] | {z['human_says_halluc_method_correct']} | "
                         f"{z['human_says_correct_method_halluc']} |")
        lines.append("")
    md = "\n".join(lines)
    (out_dir / "kappa.md").write_text(md)
    print("\n" + md)
    print(f"Written: {out_dir / 'kappa.md'}  and  {out_dir / 'kappa.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="full_001", help="run directory under the runs root (default: full_001)")
    ap.add_argument("-n", type=int, default=100, help="answers to annotate (default 100)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "human_annotation",
                    help="directory of annotations.csv and the κ report")
    ap.add_argument("--report", action="store_true", help="only print κ on what is annotated so far")
    args = ap.parse_args()

    run = RUNS / args.run
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "annotations.csv"
    if path.exists():
        df = load(path)
        print(f"Resuming {path}: {n_done(df)} / {len(df)} annotated.")
    else:
        print(f"Drawing a new sample of {args.n} answers from {args.run} (first time only, ~1 min) ...", flush=True)
        df = draw_sample(run, args.n, args.seed)
        save(df, path)
        print(f"New sample of {len(df)} answers from {args.run} (seed {args.seed}) → {path}")
    if not args.report:
        if not annotate(df, path):
            print(f"\nSaved. {len(df) - n_done(df)} left; run again to resume.")
            return
        print("\nAll answers annotated.")
    if n_done(df) < 2:
        sys.exit("Nothing to report yet.")
    report(df, run, args.out)


if __name__ == "__main__":
    main()
