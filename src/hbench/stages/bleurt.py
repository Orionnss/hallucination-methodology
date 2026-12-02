"""Stage `bleurt` (D94): BLEURT score of every generated answer against each of its reference answers.

Writes, per (generator, dataset), one row per generation: the per-reference scores, their max and the
best reference. The threshold is not applied here (that is `aggregate`), so changing it needs no GPU.
Resume: a cell is skipped if its file covers the current generations with the same BLEURT model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

from hbench.config import ExperimentCfg
from hbench.io import PartTable, write_parquet_atomic
from hbench.keys import stable_hash
from hbench.paths import RunPaths
from hbench.provenance import record_model_revision


def model_key(cfg: ExperimentCfg) -> str:
    b = cfg.labelling.bleurt
    return stable_hash(["bleurt-v1", b.hf_id, b.revision, b.max_length])


def _current(path, keys: set[str], mk: str) -> bool:
    if not path.exists():
        return False
    s = pd.read_parquet(path, columns=["gen_key", "model_key"])
    return set(s["gen_key"]) == keys and bool((s["model_key"] == mk).all())


def run(cfg: ExperimentCfg, generators: list[str] | None = None, datasets: list[str] | None = None) -> None:
    from hbench.judging.bleurt import BleurtScorer

    paths = RunPaths(cfg)
    mk = model_key(cfg)
    scorer = None
    for g in cfg.generators:
        if generators and g.name not in generators:
            continue
        for d in cfg.datasets:
            if datasets and d.name not in datasets:
                continue
            gens = PartTable(paths.generations(g.name, d.name)).read()
            if gens.empty:
                raise RuntimeError(f"bleurt: no generations for {g.name}/{d.name}; run `generate` first")
            out = paths.bleurt_scores(g.name, d.name)
            if _current(out, set(gens["key"]), mk):
                logger.info(f"bleurt: {g.name}/{d.name} already done")
                continue
            if scorer is None:
                scorer = BleurtScorer(cfg.labelling.bleurt)
                record_model_revision(cfg, "bleurt", "bleurt", cfg.labelling.bleurt.hf_id, scorer.commit)
            samples = pd.read_parquet(paths.samples(d.name))[["sample_id", "expected_answer"]]
            gens = gens.merge(samples, on="sample_id", how="left", validate="one_to_one")
            refs, cands, owner = [], [], []
            for i, r in enumerate(gens.itertuples()):
                ex = [str(a) for a in r.expected_answer]
                if not ex:
                    raise RuntimeError(f"bleurt: sample {r.sample_id} of {d.name} has no reference answer")
                refs += ex
                cands += [str(r.answer_text)] * len(ex)
                owner += [i] * len(ex)
            sc = scorer.score(refs, cands)
            owner = np.asarray(owner)
            per = [sc[owner == i] for i in range(len(gens))]
            best = [int(np.argmax(p)) for p in per]
            df = pd.DataFrame({
                "gen_key": gens["key"].values, "sample_id": gens["sample_id"].values, "generator": g.name, "dataset": d.name,
                "bleurt_max": [float(p.max()) for p in per], "bleurt_scores": [p.tolist() for p in per],
                "best_reference": [list(gens["expected_answer"].iloc[i])[b] for i, b in enumerate(best)],
                "n_references": [len(p) for p in per], "model_key": mk,
            })
            write_parquet_atomic(df, out)
            logger.info(f"bleurt: {g.name}/{d.name}: {len(df)} answers, {len(refs)} pairs, mean max-BLEURT {df['bleurt_max'].mean():.3f}")
