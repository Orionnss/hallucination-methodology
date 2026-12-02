"""BLEURT labelling (D94): scorer parity, labels from scores, separate label set, pipeline."""

import os

import numpy as np
import pandas as pd
import pytest

from hbench.config import BleurtCfg, load_config
from hbench.paths import RunPaths


@pytest.mark.skipif(not os.environ.get("HBENCH_BLEURT_TEST"), reason="downloads BLEURT-20-D12; set HBENCH_BLEURT_TEST=1")
def test_scorer_matches_bleurt_pytorch_readme():
    """bleurt-pytorch README (commit 279ca1b), BLEURT-20-D12: [0.9604414105415344, 0.8080050349235535]."""
    from hbench.judging.bleurt import BleurtScorer

    s = BleurtScorer(BleurtCfg(hf_id="lucadiliello/BLEURT-20-D12", revision="90ce39a8ceb3b9a046a7788f0005572301c3fe67", batch_size=1, device="cpu"))
    refs = ["a bird chirps by the window", "this is a random sentence"]
    cands = ["a bird chirps by the window", "this looks like a random sentence"]
    np.testing.assert_allclose(s.score(refs, cands), [0.9604414105415344, 0.8080050349235535], atol=1e-4)
    # batching and length sorting do not change the scores
    s.cfg = s.cfg.model_copy(update={"batch_size": 8})
    np.testing.assert_allclose(s.score(refs * 3, cands * 3), [0.9604414105415344, 0.8080050349235535] * 3, atol=1e-4)


def test_bleurt_cell_labels_and_agreement():
    from hbench.stages.aggregate import agreement_with_judges, bleurt_cell

    sc = pd.DataFrame({"gen_key": ["a", "b", "c", "d"], "sample_id": [1, 2, 3, 4], "bleurt_max": [0.9, 0.2, 0.5, 0.1]})
    lab, st = bleurt_cell(sc, ["a", "b", "c", "d"], 0.5, empty_keys={"d"})
    assert lab["y"].tolist() == [0, 1, 0, 1]  # 0.5 is not below the threshold → correct
    assert st["n_kept"] == 3 and st["n_hallucination"] == 1 and st["hallucination_ratio"] == pytest.approx(1 / 3)
    judge = pd.DataFrame({"gen_key": ["a", "b", "c", "d"], "y": [0, 0, 1, 1], "status": ["kept", "kept", "refusal", "kept"],
                          "empty_answer": [False, False, False, True]})
    ag = agreement_with_judges(lab, judge)
    assert ag["n_both_labelled"] == 2 and ag["agreement_with_judges"] == pytest.approx(0.5)
    with pytest.raises(RuntimeError, match="no BLEURT score"):
        bleurt_cell(sc, ["a", "z"], 0.5, set())


def test_label_sets_are_separate(make_cfg):
    cfg = load_config(make_cfg())
    b = cfg.model_copy(update={"labelling": cfg.labelling.model_copy(update={"method": "bleurt"})})
    pj, pb = RunPaths(cfg), RunPaths(b)
    assert pj.labels("g", "d") == cfg.run_dir / "labels" / "g" / "d.parquet"  # judge layout unchanged
    for f in ("labels", "folds"):
        assert getattr(pb, f)("g", "d") != getattr(pj, f)("g", "d")
    assert pb.metrics("x", "g", "d") != pj.metrics("x", "g", "d") and pb.report() != pj.report()
    assert pb.features("g", "d") == pj.features("g", "d") and pb.judge_labels("g", "d") == pj.labels("g", "d")


class _FakeScorer:
    """Deterministic pseudo-scores in [0, 1) from the pair's text (stands in for BLEURT in the pipeline test)."""

    commit = "fake"

    def __init__(self, cfg):
        pass

    def score(self, refs, cands):
        import zlib

        return np.array([zlib.crc32(f"{r}|{c}".encode()) % 1000 / 1000 for r, c in zip(refs, cands)])


def test_bleurt_pipeline(make_cfg, monkeypatch):
    from hbench.stages import aggregate, bleurt, evaluate, extract, generate, judge, report, sample

    monkeypatch.setattr("hbench.judging.bleurt.BleurtScorer", _FakeScorer)
    det = [{"name": "mean_hidden_probe", "grid": {"C": [1.0]}}]
    cfg = load_config(make_cfg(n=60, detectors=det, extraction={"batch_size": 8, "shard_size": 32, "device": "cpu"}))
    sample.run(cfg); generate.run(cfg); judge.run(cfg); aggregate.run(cfg); extract.run(cfg)
    bc = cfg.model_copy(update={"labelling": cfg.labelling.model_copy(update={"method": "bleurt"})})
    bleurt.run(bc)
    p = RunPaths(bc)
    s = pd.read_parquet(p.bleurt_scores("tiny0", "toy"))
    assert (s["n_references"] == s["bleurt_scores"].map(len)).all() and np.allclose(s["bleurt_max"], s["bleurt_scores"].map(max))
    st = aggregate.run(bc)
    assert {"agreement_with_judges", "kappa_with_judges", "mean_bleurt_max"} <= set(st.columns)
    lab = pd.read_parquet(p.labels("tiny0", "toy"))
    assert (lab["y"] == (lab["bleurt_max"] < 0.5).astype(int)).all()
    judge_lab = pd.read_parquet(RunPaths(cfg).labels("tiny0", "toy"))
    assert "votes" in judge_lab  # judge labels untouched
    evaluate.run(bc)
    assert p.metrics("mean_hidden_probe", "tiny0", "toy").exists() and not RunPaths(cfg).metrics("mean_hidden_probe", "tiny0", "toy").exists()
    out = report.run(bc)
    assert out == p.report() and "BLEURT (D94)" in (out / "summary.md").read_text()
    mtime = p.bleurt_scores("tiny0", "toy").stat().st_mtime_ns
    bleurt.run(bc)  # resume
    assert p.bleurt_scores("tiny0", "toy").stat().st_mtime_ns == mtime
