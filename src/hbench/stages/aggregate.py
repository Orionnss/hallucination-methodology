"""Stage `aggregate` (prompt §2.4): labels ℓ_i, y_i and the labelling statistics for each (generator, dataset)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import cohen_kappa_score

from hbench.config import ExperimentCfg
from hbench.io import PartTable, write_parquet_atomic
from hbench.judging.aggregate import (
    DISCARD_NO_VOTE,
    DISCARD_REFUSAL,
    DISCARD_TIE,
    KEPT,
    map_label,
    mean_pairwise_cohen_kappa,
)
from hbench.judging.judges import judge_prompt_hash
from hbench.judging.labels import CORRECT, INCORRECT, PARSE_ERROR
from hbench.stages.judge import vote_key_suffix
from hbench.paths import RunPaths


def aggregate_cell(
    votes: pd.DataFrame, judges: list[str], gen_keys: list[str], empty_keys: set[str] | None = None
) -> tuple[pd.DataFrame, dict]:
    """votes: rows (gen_key, sample_id, judge, vote). Every judge must have voted on every generated sample."""
    wide = votes.pivot(index="gen_key", columns="judge", values="vote")
    missing_j = [j for j in judges if j not in wide.columns]
    if missing_j:
        raise RuntimeError(f"no votes from judges {missing_j}; run `judge` first")
    wide = wide.reindex(index=gen_keys, columns=judges)
    if wide.isna().any().any():
        n_missing = int(wide.isna().sum().sum())
        raise RuntimeError(f"{n_missing} votes are missing; run `judge` to completion first")
    sid = votes.drop_duplicates("gen_key").set_index("gen_key")["sample_id"]
    rows = []
    for k, r in wide.iterrows():
        vs = r.tolist()
        lab, y, status = map_label(vs)
        rows.append({"gen_key": k, "sample_id": sid[k], "label": lab, "y": y, "status": status, "votes": vs})
    lab_df = pd.DataFrame(rows)
    lab_df["y"] = lab_df["y"].astype("Int8")
    # An answer that is only EOS has no answer span: excluded for all detectors (DECISIONS.md D30).
    lab_df["empty_answer"] = lab_df["gen_key"].isin(empty_keys or set())
    n = len(lab_df)
    st = lab_df["status"].value_counts()
    labelled = lab_df[lab_df["status"] == KEPT]
    kept = labelled[~labelled["empty_answer"]]
    kappa, n_pairs = mean_pairwise_cohen_kappa({j: wide[j].tolist() for j in judges})
    stats = {
        "n": n,
        "n_kept": len(kept),
        "empty_answer_count": int(lab_df["empty_answer"].sum()),
        "empty_answer_kept_label": int(labelled["empty_answer"].sum()),
        "refusal_rate": st.get(DISCARD_REFUSAL, 0) / n,
        "tie_rate": st.get(DISCARD_TIE, 0) / n,
        "no_valid_vote_rate": st.get(DISCARD_NO_VOTE, 0) / n,
        "parse_error_count": int((wide == PARSE_ERROR).sum().sum()),
        "n_hallucination": int((kept["y"] == 1).sum()),
        "n_correct": int((kept["y"] == 0).sum()),
        "hallucination_ratio": float((kept["y"] == 1).mean()) if len(kept) else float("nan"),
        "mean_pairwise_cohen_kappa": kappa,
        "n_judge_pairs_kappa": n_pairs,
        "n_judges": len(judges),
    }
    return lab_df, stats


def bleurt_cell(scores: pd.DataFrame, gen_keys: list[str], threshold: float, empty_keys: set[str]) -> tuple[pd.DataFrame, dict]:
    """D94: y = 1 (hallucination) if the max BLEURT over the references is below the threshold. Every
    answer gets a label (no refusal or tie); empty answers are excluded downstream as with judges (D30)."""
    s = scores.set_index("gen_key")
    missing = [k for k in gen_keys if k not in s.index]
    if missing:
        raise RuntimeError(f"{len(missing)} generations have no BLEURT score; run `bleurt` first")
    s = s.loc[gen_keys]
    y = (s["bleurt_max"] < threshold).astype(int)
    lab_df = pd.DataFrame({"gen_key": gen_keys, "sample_id": s["sample_id"].values,
                           "label": np.where(y == 1, INCORRECT, CORRECT), "y": y.values, "status": KEPT,
                           "bleurt_max": s["bleurt_max"].values})
    lab_df["y"] = lab_df["y"].astype("Int8")
    lab_df["empty_answer"] = lab_df["gen_key"].isin(empty_keys)
    kept = lab_df[~lab_df["empty_answer"]]
    n = len(lab_df)
    stats = {
        "n": n, "n_kept": len(kept), "empty_answer_count": int(lab_df["empty_answer"].sum()), "empty_answer_kept_label": int(lab_df["empty_answer"].sum()),
        "refusal_rate": 0.0, "tie_rate": 0.0, "no_valid_vote_rate": 0.0, "parse_error_count": 0,
        "n_hallucination": int((kept["y"] == 1).sum()), "n_correct": int((kept["y"] == 0).sum()),
        "hallucination_ratio": float((kept["y"] == 1).mean()) if len(kept) else float("nan"),
        "mean_pairwise_cohen_kappa": float("nan"), "n_judge_pairs_kappa": 0, "n_judges": 0,
        "bleurt_threshold": threshold, "mean_bleurt_max": float(kept["bleurt_max"].mean()),
    }
    return lab_df, stats


def normalise_exact(text: str) -> str:
    """D97: SQuAD's answer normalisation (`normalize_answer` of the official SQuAD v1.1/v2.0 evaluation
    script): lower case, ASCII punctuation removed, the articles a/an/the removed, whitespace collapsed."""
    import re
    import string

    t = str(text).lower()
    t = "".join(ch for ch in t if ch not in set(string.punctuation))
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def contains_words(answer: str, reference: str) -> bool:
    """D98: the normalised reference appears in the normalised answer as a run of whole words
    ("18" in "18 years old", not in "1987"). A reference that normalises to nothing never matches."""
    ref = normalise_exact(reference).split()
    ans = normalise_exact(answer).split()
    return bool(ref) and any(ans[i : i + len(ref)] == ref for i in range(len(ans) - len(ref) + 1))


def _matches_equal(answer: str, reference: str) -> bool:
    return normalise_exact(answer) == normalise_exact(reference)


MATCHERS = {"exact_match": _matches_equal, "contains": contains_words}


def exact_match_cell(gens: pd.DataFrame, expected: pd.Series, empty_keys: set[str], method: str = "exact_match") -> tuple[pd.DataFrame, dict]:
    """D97: y = 0 (correct) if the answer equals one of the reference answers after `normalise_exact` (SQuAD normalisation),
    else 1 (hallucination). gens: rows (key, sample_id, answer_text); expected: sample_id → list of
    references. Every answer gets a label (no refusal or tie); empty answers are excluded downstream (D30)."""
    match = MATCHERS[method]  # D97 (equality) or D98 (whole-word containment)
    missing = sorted(set(gens["sample_id"]) - set(expected.index))
    if missing:
        raise RuntimeError(f"{len(missing)} generations have no reference answers, e.g. sample {missing[0]}")
    matched = []
    for r in gens.itertuples():
        refs = list(expected[r.sample_id])
        if not refs:
            raise RuntimeError(f"sample {r.sample_id} has no reference answer")
        matched.append(next((ref for ref in refs if match(r.answer_text, ref)), None))
    y = np.array([0 if m is not None else 1 for m in matched])
    lab_df = pd.DataFrame({"gen_key": gens["key"].values, "sample_id": gens["sample_id"].values,
                           "label": np.where(y == 1, INCORRECT, CORRECT), "y": y, "status": KEPT, "matched_reference": matched})
    lab_df["y"] = lab_df["y"].astype("Int8")
    lab_df["empty_answer"] = lab_df["gen_key"].isin(empty_keys)
    kept = lab_df[~lab_df["empty_answer"]]
    n = len(lab_df)
    stats = {
        "n": n, "n_kept": len(kept), "empty_answer_count": int(lab_df["empty_answer"].sum()), "empty_answer_kept_label": int(lab_df["empty_answer"].sum()),
        "refusal_rate": 0.0, "tie_rate": 0.0, "no_valid_vote_rate": 0.0, "parse_error_count": 0,
        "n_hallucination": int((kept["y"] == 1).sum()), "n_correct": int((kept["y"] == 0).sum()),
        "hallucination_ratio": float((kept["y"] == 1).mean()) if len(kept) else float("nan"),
        "mean_pairwise_cohen_kappa": float("nan"), "n_judge_pairs_kappa": 0, "n_judges": 0,
    }
    return lab_df, stats


def agreement_with_judges(lab_df: pd.DataFrame, judge_lab: pd.DataFrame) -> dict:
    """On the answers both label (judge status kept, non-empty): share of equal labels and Cohen's κ."""
    a = lab_df[~lab_df["empty_answer"]].set_index("gen_key")["y"]
    j = judge_lab[(judge_lab["status"] == KEPT) & ~judge_lab["empty_answer"]].set_index("gen_key")["y"]
    common = a.index.intersection(j.index)
    if len(common) == 0:
        return {"n_both_labelled": 0, "agreement_with_judges": float("nan"), "kappa_with_judges": float("nan")}
    x, z = a.loc[common].astype(int), j.loc[common].astype(int)
    k = cohen_kappa_score(x, z) if len(set(x) | set(z)) > 1 else float("nan")
    return {"n_both_labelled": len(common), "agreement_with_judges": float((x == z).mean()), "kappa_with_judges": float(k)}


def run(cfg: ExperimentCfg) -> pd.DataFrame:
    if cfg.labelling.method == "bleurt":
        return run_bleurt(cfg)
    if cfg.labelling.method in MATCHERS:
        return run_exact_match(cfg)
    paths = RunPaths(cfg)
    judges = [j.name for j in cfg.judges]
    jh = judge_prompt_hash(cfg)
    suffix = {j.name: vote_key_suffix(cfg, j, jh) for j in cfg.judges}
    all_stats = []
    for g in cfg.generators:
        for d in cfg.datasets:
            gens = PartTable(paths.generations(g.name, d.name)).read()
            votes = pd.concat([PartTable(paths.votes(j, g.name, d.name)).read() for j in judges], ignore_index=True)
            if gens.empty or votes.empty:
                raise RuntimeError(f"aggregate: missing generations or votes for {g.name}/{d.name}")
            # Only the votes on the current generations, with the current judge settings, count. Votes
            # made with older settings stay on disk (resume never overwrites) but are ignored here.
            votes = votes[votes["key"] == votes["gen_key"] + votes["judge"].map(suffix)]
            empty = set(gens.loc[gens["answer_n_tokens"] == 0, "key"])
            lab_df, stats = aggregate_cell(votes, judges, gens["key"].tolist(), empty)
            lab_df.insert(0, "generator", g.name)
            lab_df.insert(0, "dataset", d.name)
            write_parquet_atomic(lab_df, paths.labels(g.name, d.name))
            all_stats.append({"generator": g.name, "dataset": d.name, **stats})
            logger.info(f"aggregate: {g.name}/{d.name}: {stats}")
    out = pd.DataFrame(all_stats)
    write_parquet_atomic(out, paths.label_stats())
    return out


def run_bleurt(cfg: ExperimentCfg) -> pd.DataFrame:
    from hbench.stages.bleurt import model_key

    paths = RunPaths(cfg)
    mk = model_key(cfg)
    all_stats = []
    for g in cfg.generators:
        for d in cfg.datasets:
            gens = PartTable(paths.generations(g.name, d.name)).read()
            p = paths.bleurt_scores(g.name, d.name)
            if gens.empty or not p.exists():
                raise RuntimeError(f"aggregate: missing generations or BLEURT scores for {g.name}/{d.name}")
            scores = pd.read_parquet(p)
            if not (scores["model_key"] == mk).all():
                raise RuntimeError(f"aggregate: BLEURT scores of {g.name}/{d.name} were made with other BLEURT settings; run `bleurt`")
            empty = set(gens.loc[gens["answer_n_tokens"] == 0, "key"])
            lab_df, stats = bleurt_cell(scores, gens["key"].tolist(), cfg.labelling.bleurt.threshold, empty)
            jp = paths.judge_labels(g.name, d.name)
            if jp.exists():
                stats.update(agreement_with_judges(lab_df, pd.read_parquet(jp)))
            lab_df.insert(0, "generator", g.name)
            lab_df.insert(0, "dataset", d.name)
            write_parquet_atomic(lab_df, paths.labels(g.name, d.name))
            all_stats.append({"generator": g.name, "dataset": d.name, **stats})
            logger.info(f"aggregate (bleurt): {g.name}/{d.name}: {stats}")
    out = pd.DataFrame(all_stats)
    write_parquet_atomic(out, paths.label_stats())
    return out


def run_exact_match(cfg: ExperimentCfg) -> pd.DataFrame:
    """D97 (exact_match) / D98 (contains): labels from the generations and the reference answers; CPU only."""
    paths = RunPaths(cfg)
    all_stats = []
    for g in cfg.generators:
        for d in cfg.datasets:
            gens = PartTable(paths.generations(g.name, d.name)).read()
            if gens.empty:
                raise RuntimeError(f"aggregate: missing generations for {g.name}/{d.name}")
            expected = pd.read_parquet(paths.samples(d.name)).set_index("sample_id")["expected_answer"]
            empty = set(gens.loc[gens["answer_n_tokens"] == 0, "key"])
            lab_df, stats = exact_match_cell(gens, expected, empty, cfg.labelling.method)
            jp = paths.judge_labels(g.name, d.name)
            if jp.exists():
                stats.update(agreement_with_judges(lab_df, pd.read_parquet(jp)))
            lab_df.insert(0, "generator", g.name)
            lab_df.insert(0, "dataset", d.name)
            write_parquet_atomic(lab_df, paths.labels(g.name, d.name))
            all_stats.append({"generator": g.name, "dataset": d.name, **stats})
            logger.info(f"aggregate ({cfg.labelling.method}): {g.name}/{d.name}: {stats}")
    out = pd.DataFrame(all_stats)
    write_parquet_atomic(out, paths.label_stats())
    return out
