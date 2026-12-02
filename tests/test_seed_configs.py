"""5-seed experiment (D91): the seed configs follow full.yaml, and the `seeds` stage aggregates runs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hbench.config import load_config
from hbench.metrics import METRICS

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3, 4)


def test_seed_configs_follow_full_yaml():
    from hbench.stages.seeds import check_same_experiment

    full = load_config(ROOT / "configs" / "full.yaml")
    cfgs = [full] + [load_config(ROOT / "configs" / f"full_seed{s}.yaml") for s in SEEDS]
    assert [c.seed for c in cfgs] == [0, *SEEDS]
    assert len({c.run_id for c in cfgs}) == 5
    check_same_experiment(cfgs)  # raises if a seed config drifted from full.yaml


def _fake_runs(tmp_path, seeds=(0, 1, 2)):
    """Copies of full.yaml in a temporary output dir, with synthetic metrics files."""
    base = load_config(ROOT / "configs" / "full.yaml")
    cfgs = [base.model_copy(update={"seed": s, "run_id": f"r{s}", "output_dir": str(tmp_path)}) for s in seeds]
    for c in cfgs:
        for i, det in enumerate(c.detectors):
            for g in c.generators:
                for d in c.datasets:
                    p = Path(c.run_dir) / "metrics" / det.name / g.name / f"{d.name}.parquet"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    rows = [{"detector": det.name, "generator": g.name, "dataset": d.name, "repeat": 0, "fold": f, "labels_hash": "h",
                             **{m: 0.5 + 0.01 * i + 0.001 * c.seed + 0.0001 * f for m in METRICS}, "flags": []} for f in range(5)]
                    pd.DataFrame(rows).to_parquet(p)
    return cfgs


def test_seeds_stage(tmp_path):
    from hbench.stages import seeds

    cfgs = _fake_runs(tmp_path)
    out = seeds.run(cfgs, tmp_path / "agg")
    agg = pd.read_csv(out / "tables" / "mean_std_over_seeds.csv")
    first = cfgs[0].detectors[0].name
    r = agg[(agg["detector"] == first) & (agg["metric"] == "auroc") & (agg["generator"] == "gemma-3-12b-it") & (agg["dataset"] == "triviaqa")].iloc[0]
    # per seed: mean over folds = 0.5 + 0.001·seed + 0.0002; over seeds 0, 1, 2: mean 0.5012, std 0.001
    assert r["mean"] == pytest.approx(0.5012) and r["std"] == pytest.approx(0.001) and r["n_seeds"] == 3
    allc = agg[(agg["detector"] == first) & (agg["metric"] == "auroc") & (agg["generator"] == "all cells")].iloc[0]
    assert allc["mean"] == pytest.approx(0.5012) and allc["std"] == pytest.approx(0.001)
    s = (out / "summary.md").read_text()
    assert "# Results over 3 seeds" in s and "mean over cells" in s and "Feature × classifier grid, tuned classifiers" in s
    assert "± 0.001" in s and "**" in s
    assert (out / "tables" / "auroc_main.tex").exists() and (out / "tables" / "mcc_tuned.tex").exists()
    assert len(pd.read_csv(out / "tables" / "per_seed.csv")["seed"].unique()) == 3


def test_seeds_rejects_different_experiments(tmp_path):
    from hbench.stages.seeds import check_same_experiment

    a, b = _fake_runs(tmp_path, seeds=(0, 1))
    with pytest.raises(ValueError, match="more than seed"):
        check_same_experiment([a, b.model_copy(update={"n": 10})])
    with pytest.raises(ValueError, match="duplicate seeds"):
        check_same_experiment([a, a.model_copy(update={"run_id": "x"})])


def test_bleurt_configs_follow_judge_configs():
    """D94: each *_bleurt.yaml equals its judge config except labelling.method."""
    for name in ["full"] + [f"full_seed{s}" for s in SEEDS]:
        a = load_config(ROOT / "configs" / f"{name}.yaml")
        b = load_config(ROOT / "configs" / f"{name}_bleurt.yaml")
        assert a.labelling.method == "judges" and b.labelling.method == "bleurt"
        assert a.model_dump(mode="json", exclude={"labelling"}) == b.model_dump(mode="json", exclude={"labelling"})


SEEDS_2K = (5, 6, 7, 8, 9)


def test_2k_seed_configs_follow_full_yaml():
    """n = 2000 experiment, seeds 5–9: full.yaml except run_id, seed and n; BLEURT twins differ only in labelling."""
    from hbench.stages.seeds import check_same_experiment

    full = load_config(ROOT / "configs" / "full.yaml")
    cfgs = [load_config(ROOT / "configs" / f"full2k_seed{s}.yaml") for s in SEEDS_2K]
    assert [c.seed for c in cfgs] == list(SEEDS_2K) and {c.n for c in cfgs} == {2000}
    assert [c.run_id for c in cfgs] == [f"full_002_seed{s}" for s in SEEDS_2K]
    check_same_experiment(cfgs)
    skip = {"run_id", "seed", "n"}
    assert cfgs[0].model_dump(mode="json", exclude=skip) == full.model_dump(mode="json", exclude=skip)
    for s, a in zip(SEEDS_2K, cfgs):
        b = load_config(ROOT / "configs" / f"full2k_seed{s}_bleurt.yaml")
        assert a.labelling.method == "judges" and b.labelling.method == "bleurt"
        assert a.model_dump(mode="json", exclude={"labelling"}) == b.model_dump(mode="json", exclude={"labelling"})
