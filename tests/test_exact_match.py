"""Exact-match labelling (D97): correct iff the answer equals a reference after SQuAD normalisation."""

from pathlib import Path

import pandas as pd
import pytest

from hbench.config import load_config
from hbench.stages.aggregate import contains_words, exact_match_cell, normalise_exact

ROOT = Path(__file__).resolve().parents[1]


def test_squad_normalisation():
    assert normalise_exact("  Paris \n") == "paris"
    assert normalise_exact("Paris.") == "paris"  # punctuation removed
    assert normalise_exact("The Beatles") == normalise_exact("beatles")  # articles removed
    assert normalise_exact("A  Tale of   Two Cities!") == "tale of two cities"
    assert normalise_exact("Theatre") == "theatre"  # only whole-word articles
    assert normalise_exact("54 Mbit/s") == "54 mbits"
    assert normalise_exact("18 years old.") != normalise_exact("18")  # still an exact match, not containment


def test_exact_match_cell():
    gens = pd.DataFrame({"key": ["k1", "k2", "k3", "k4"], "sample_id": [1, 2, 3, 4],
                         "answer_text": [" PARIS.", "Paris, France", "The 1972", ""]})
    expected = pd.Series({1: ["Paris"], 2: ["Paris"], 3: ["December 1972", "1972 "], 4: ["x"]})
    lab, st = exact_match_cell(gens, expected, empty_keys={"k4"})
    assert lab["y"].tolist() == [0, 1, 0, 1]
    assert lab["matched_reference"].tolist() == ["Paris", None, "1972 ", None]
    assert st["n"] == 4 and st["n_kept"] == 3 and st["n_correct"] == 2 and st["n_hallucination"] == 1
    assert (lab["status"] == "kept").all() and lab["empty_answer"].tolist() == [False, False, False, True]


def test_contains_whole_words():
    assert contains_words("18 years old.", "18")
    assert not contains_words("He was born in 1987.", "18")  # whole words only
    assert not contains_words("It happens often.", "ten")
    assert contains_words("The song was written by Bobby Scott and Bob Russell.", "Bobby Scott")
    assert contains_words("Paris, France", "paris")
    assert not contains_words("Paris", "Paris, France")  # the reference must be inside the answer
    assert not contains_words("anything", "The")  # a reference that normalises to nothing never matches


def test_contains_cell():
    gens = pd.DataFrame({"key": ["k1", "k2", "k3"], "sample_id": [1, 2, 3], "answer_text": ["She was 18 years old.", "1987", "Lyon"]})
    expected = pd.Series({1: ["18"], 2: ["18"], 3: ["Paris", "Lyon, France"]})
    lab, st = exact_match_cell(gens, expected, set(), method="contains")
    assert lab["y"].tolist() == [0, 1, 1] and lab["matched_reference"].tolist() == ["18", None, None]
    lab, _ = exact_match_cell(gens, expected, set(), method="exact_match")
    assert lab["y"].tolist() == [1, 1, 1]


def test_missing_references_raise():
    gens = pd.DataFrame({"key": ["k1"], "sample_id": [9], "answer_text": ["a"]})
    with pytest.raises(RuntimeError, match="no reference answers"):
        exact_match_cell(gens, pd.Series({1: ["a"]}), set())


@pytest.mark.parametrize("name", ["full"] + [f"full_seed{s}" for s in (1, 2, 3, 4)] + [f"full2k_seed{s}" for s in (5, 6, 7, 8, 9)])
def test_exact_configs_follow_judge_configs(name):
    a = load_config(ROOT / "configs" / f"{name}.yaml")
    b = load_config(ROOT / "configs" / f"{name}_exact.yaml")
    assert a.labelling.method == "judges" and b.labelling.method == "exact_match"
    assert a.model_dump(mode="json", exclude={"labelling"}) == b.model_dump(mode="json", exclude={"labelling"})


@pytest.mark.parametrize("name", ["full"] + [f"full_seed{s}" for s in (1, 2, 3, 4)] + [f"full2k_seed{s}" for s in (5, 6, 7, 8, 9)])
def test_contains_configs_follow_judge_configs(name):
    a = load_config(ROOT / "configs" / f"{name}.yaml")
    b = load_config(ROOT / "configs" / f"{name}_contains.yaml")
    assert b.labelling.method == "contains"
    assert a.model_dump(mode="json", exclude={"labelling"}) == b.model_dump(mode="json", exclude={"labelling"})
