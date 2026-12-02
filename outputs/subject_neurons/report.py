"""Writes report.md from results/ (both settings): counts vs null, stability, decoding, specificity margin,
hallucination link. Usage: python report.py"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TAGS = {"magnitude_q0.95_p0.8": "active = top 5% |value| of the layer", "magnitude_q0.99_p0.8": "active = top 1%"}
GEN = {"gemma-3-12b-it": "Gemma-3-12B", "qwen3-14b": "Qwen3-14B"}


def main():
    md = ["# Subject-specific units in SQuAD v2 answers (TF-IDF)", "",
          "Last-answer-token residual stream, all layers; SQuAD v2 answers of seeds 0–4 pooled, one per question "
          "(Gemma 3,550, Qwen 3,539). Always active in a subject: active in ≥ 80% of its answers. "
          "Single-subject term: always active in exactly one subject (idf = log S). Top k = 20 terms per subject.", ""]
    for tag, desc in TAGS.items():
        S = json.loads((RES / f"summary_{tag}.json").read_text())
        T = pd.read_parquet(RES / f"top_terms_{tag}.parquet")
        md += [f"## {desc}", "",
               "| Generator | Subjects | Always active (any) | in every subject | single-subject | shuffled mean | "
               "subjects above null (p < 0.05) | split-half Jaccard (null) | decoding: selected / random / chance | "
               "overlap with Cohen's d top-k | hallucination AUROC, mean over subjects |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in GEN:
            for sc in ("broad", "article"):
                s = S[g][sc]
                per = pd.DataFrame(s["per_subject"])
                md.append(f"| {GEN[g]} | {'8 broad' if sc == 'broad' else '35 articles'} | {s['terms_always_any']} | "
                          f"{s['terms_always_all']} | {s['terms_single_subject']} | {s['null_single_subject_total_mean']:.0f} | "
                          f"{int((per['p_value'] < 0.05).sum())}/{len(per)} | {per['jaccard_split_half'].mean():.2f} "
                          f"({per['jaccard_null'].mean():.2f}) | {s['decoding_selected']:.2f} / {s['decoding_random']:.2f} / "
                          f"{s['decoding_chance']:.2f} | {per['overlap_with_cohens_d_topk'].mean():.2f} | "
                          f"{per['auroc_halluc_lower_activity'].mean():.2f} |")
        # specificity margin of the top terms: tf in the subject minus the highest tf in another subject
        md += ["", "Specificity margin of the top-20 terms (tf in the subject − highest tf in any other subject):", "",
               "| Generator | Subjects | median margin | share of terms with margin ≥ 0.2 | median tf elsewhere (mean over other subjects) |",
               "|---|---|---|---|---|"]
        for g in GEN:
            for sc in ("broad", "article"):
                tf = np.load(RES / f"{g}_{sc}_{tag}_tf.npy").astype(np.float32)
                subj = S[g][sc]["subjects"]
                t = T[(T["generator"] == g) & (T["scheme"] == sc)]
                L = len(S[g][sc]["layer_profile"]["any"])
                d = tf.shape[1] // 2 // L
                idx = (t["layer"] * d + t["dim"] + np.where(t["sign"] == "+", 0, L * d)).to_numpy()
                si = t["subject"].map({s: i for i, s in enumerate(subj)}).to_numpy()
                own = tf[si, idx]
                other = np.array([np.delete(tf[:, j], i).max() for i, j in zip(si, idx)])
                margin = own - other
                md.append(f"| {GEN[g]} | {'8 broad' if sc == 'broad' else '35 articles'} | {np.median(margin):.3f} | "
                          f"{(margin >= 0.2).mean():.0%} | {t['tf_other_mean'].median():.2f} |")
        md.append("")
    (HERE / "report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
