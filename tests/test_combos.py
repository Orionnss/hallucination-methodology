"""Feature × classifier grid (D89): the diagonal reproduces the published detectors exactly; the
off-diagonal combinations are registered and run; the report section is built."""

import numpy as np
import pandas as pd
import pytest


def _data(shape, seed=0, n=80):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, *shape)).astype(np.float32)
    X[y == 1] += 0.3
    return X, y


def test_diagonal_equals_published():
    from hbench.pool.combos import ComboClassifier, _views
    from hbench.pool.methods.icr_probe import ICRProbeClassifier
    from hbench.pool.methods.lapeigvals import LapEigvalsLR
    from hbench.pool.methods.saplma_reimpl import SaplmaReimplMLP

    v = _views()
    X, y = _data((3, 2, 10))
    for hp in ({"k": 5, "layer": "all"}, {"k": 10, "layer": 1}):
        a = ComboClassifier(v["lapeigvals_feat"], "pca_lr", seed=0, **hp).fit(X, y).predict_proba(X)
        b = LapEigvalsLR(seed=0, **hp).fit(X, y).predict_proba(X)
        np.testing.assert_array_equal(a, b)
    X, y = _data((4, 16))
    a = ComboClassifier(v["hidden_feat"], "saplma_mlp", seed=0, layer=2).fit(X, y).predict_proba(X)
    b = SaplmaReimplMLP(layer=2, seed=0).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    X, y = _data((6,))
    a = ComboClassifier(v["icr_feat"], "icr_mlp", seed=0).fit(X, y).predict_proba(X)
    b = ICRProbeClassifier(seed=0).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_registry_and_off_diagonal_run():
    from hbench.pool.combos import axes
    from hbench.pool.registry import REGISTRY, resolve_grid

    tuned = sorted(n for n, s in REGISTRY.items() if s.group == "tuned")
    assert all(n.endswith("+tuned") for n in tuned)
    assert len([n for n in tuned if axes(n) is not None]) == 9 and set(tuned) - {n for n in tuned if axes(n)} == {"charm+tuned"}  # D96
    g = resolve_grid(REGISTRY["hidden_feat+icr_mlp+tuned"], {}, n_layers=4)
    assert g["layer"] == [0, 1, 2, 3] and 5e-4 in g["lr"] and 50 in g["epochs"]
    assert resolve_grid(REGISTRY["icr_feat+pca_lr+tuned"], {}, n_layers=6)["pca_dim"] == [8, 16, 32, 64, 128, 256, 512]
    cross = sorted(n for n, s in REGISTRY.items() if s.group == "cross" and not s.gpu)  # TabICL, TabPFN: test_fm_* (D102, D103)
    assert cross == sorted([
        "lapeigvals_feat+icr_mlp", "lapeigvals_feat+saplma_mlp", "icr_feat+pca_lr",
        "icr_feat+saplma_mlp", "hidden_feat+pca_lr", "hidden_feat+icr_mlp",
    ])
    shapes = {"lapeigvals_feat": (3, 2, 10), "icr_feat": (6,), "hidden_feat": (4, 16)}
    for name in cross:
        spec = REGISTRY[name]
        X, y = _data(shapes[name.split("+")[0]])
        grid = resolve_grid(spec, {}, n_layers=X.shape[1], X=X)
        hp = {k: v[0] for k, v in grid.items()}
        p = spec.classifier(**hp, seed=0).fit(X, y).predict_proba(X)
        assert p.shape == (len(y),) and np.all((p >= 0) & (p <= 1)), name
    assert resolve_grid(REGISTRY["hidden_feat+pca_lr"], {}, n_layers=4)["layer"] == [0, 1, 2, 3]


def test_cross_section(tmp_path):
    from hbench.stages.report import cross_section

    dets = ["lapeigvals", "icr_probe", "saplma_reimpl", "icr_feat+pca_lr", "hidden_feat+icr_mlp"]
    rows = [{"detector": d, "generator": "g", "dataset": c, "fold": f, "auroc": 0.6 + 0.05 * i + 0.01 * f, "mcc": 0.2 + 0.01 * i}
            for i, d in enumerate(dets) for c in ("a", "b") for f in range(3)]
    md = "\n".join(cross_section(pd.DataFrame(rows), [("g", "a"), ("g", "b")], tmp_path))
    assert "## Feature × classifier grid" in md and "icr_feat × pca_lr" in md and "icr_feat × icr_mlp †" in md
    mat = pd.read_csv(tmp_path / "cross_auroc_matrix.csv", index_col=0)
    assert mat.loc["icr_feat", "pca_lr"] == pytest.approx(0.6 + 0.05 * 3 + 0.01)
    assert np.isnan(mat.loc["lapeigvals_feat", "icr_mlp"])  # not evaluated → empty cell
    assert r"\textbf{" in (tmp_path / "cross_mcc.tex").read_text()
    assert cross_section(pd.DataFrame(rows[:6]), [("g", "a")], tmp_path) == []  # no combination → no section


def test_tuned_head_params_reach_the_classifier():
    """Tuned variants at the published values give the untuned predictions; other values change them."""
    from hbench.pool.combos import ComboClassifier, _views

    v = _views()
    X, y = _data((4, 16))
    base = ComboClassifier(v["hidden_feat"], "saplma_mlp", seed=0, layer=1).fit(X, y).predict_proba(X)
    same = ComboClassifier(v["hidden_feat"], "saplma_mlp", seed=0, layer=1, lr=1e-3, epochs=5).fit(X, y).predict_proba(X)
    other = ComboClassifier(v["hidden_feat"], "saplma_mlp", seed=0, layer=1, lr=1e-2, epochs=20).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(base, same)
    assert not np.allclose(base, other)
    c = ComboClassifier(v["hidden_feat"], "pca_lr", seed=0, layer=1, pca_dim=8).fit(X, y)
    assert c.h.m.model.named_steps["pca"].n_components == 8
    c = ComboClassifier(v["icr_feat"], "icr_mlp", seed=0, lr=1e-3, epochs=25)
    assert c.head_params == {"lr": 1e-3, "epochs": 25} and c.view_params == {}


def test_tuned_section(tmp_path):
    from hbench.stages.report import cross_section

    dets = ["lapeigvals", "icr_probe", "icr_feat+pca_lr", "icr_feat+pca_lr+tuned", "icr_feat+icr_mlp+tuned"]
    rows = [{"detector": d, "generator": "g", "dataset": "a", "fold": f, "auroc": 0.6 + 0.05 * i, "mcc": 0.2}
            for i, d in enumerate(dets) for f in range(3)]
    m = pd.DataFrame(rows)
    untuned = "\n".join(cross_section(m, [("g", "a")], tmp_path))
    tuned = "\n".join(cross_section(m, [("g", "a")], tmp_path, tuned=True))
    assert "tuned classifiers" not in untuned and "+tuned" not in untuned
    assert "## Feature × classifier grid, tuned classifiers" in tuned and "icr_feat × icr_mlp †" in tuned
    mat = pd.read_csv(tmp_path / "tuned_grid_auroc_matrix.csv", index_col=0)
    assert mat.loc["icr_feat", "pca_lr"] == pytest.approx(0.6 + 0.05 * 3)


# ---------- tabular foundation-model heads: TabICL (D102), TabPFN v2 (D103) ----------
# Fake tabicl / tabpfn modules: no checkpoint download, no GPU.

FM_HEADS = ["tabicl", "tabpfn"]


@pytest.fixture
def fake_fm(monkeypatch):
    import sys
    import types

    calls = []

    class FakeClassifier:
        def __init__(self, **kw):
            self.kw = kw

        @classmethod
        def create_default_for_version(cls, version, **kw):  # tabpfn's constructor for a given checkpoint
            return cls(version=version, **kw)

        def fit(self, X, y):
            calls.append({"fit_shape": X.shape, "dtype": X.dtype, **self.kw})
            self.classes_ = np.unique(y)
            self.w = np.linalg.lstsq(np.c_[X, np.ones(len(X))], y - y.mean(), rcond=None)[0]
            return self

        def predict_proba(self, X):
            calls.append({"predict_shape": X.shape})
            p1 = 1 / (1 + np.exp(-np.c_[X, np.ones(len(X))] @ self.w))
            return np.c_[1 - p1, p1]

    tabicl = types.ModuleType("tabicl")
    tabicl.TabICLClassifier = FakeClassifier
    tabpfn = types.ModuleType("tabpfn")
    tabpfn.TabPFNClassifier = FakeClassifier
    constants = types.ModuleType("tabpfn.constants")
    constants.ModelVersion = types.SimpleNamespace(V2="v2", V3_5="v3.5")
    monkeypatch.setitem(sys.modules, "tabicl", tabicl)
    monkeypatch.setitem(sys.modules, "tabpfn", tabpfn)
    monkeypatch.setitem(sys.modules, "tabpfn.constants", constants)
    return calls


@pytest.mark.parametrize("head", FM_HEADS)
def test_fm_head_pca_only_when_wide(fake_fm, head):
    from hbench.pool.combos import HEADS

    cls = HEADS[head]
    X, y = _data((48,), n=300)
    p = cls(seed=7).fit(X, y).predict_proba(X)
    assert p.shape == (300,) and np.all((p >= 0) & (p <= 1)) and np.mean(p[y == 1]) > np.mean(p[y == 0])
    assert fake_fm[0]["fit_shape"] == (300, 48) and fake_fm[0]["random_state"] == 7 and fake_fm[0]["n_estimators"] == 8
    assert fake_fm[0]["device"] in ("cpu", "cuda") or fake_fm[0]["device"].startswith("cuda:")
    if head == "tabpfn":
        assert fake_fm[0]["version"] == "v2"  # the v2 checkpoint, not the package default (3.5, licence-gated; D103)
    fake_fm.clear()
    X, y = _data((600,), n=300)
    h = cls(seed=7).fit(X, y)
    h.predict_proba(X[:10])
    assert fake_fm[0]["fit_shape"] == (300, 256) and fake_fm[0]["dtype"] == np.float32  # PCA in the training fold
    assert fake_fm[1]["predict_shape"] == (10, 256)
    fake_fm.clear()
    cls(seed=7).fit(*_data((600,), n=100))
    assert fake_fm[0]["fit_shape"] == (100, 100)  # PCA cannot exceed the number of training rows


def test_fm_heads_registered_as_gpu_detectors(fake_fm):
    from hbench.pool.combos import GPU_MAX_JOBS, axes
    from hbench.pool.registry import REGISTRY, resolve_grid

    shapes = {"lapeigvals_feat": (3, 2, 10), "icr_feat": (6,), "hidden_feat": (4, 16)}
    every = []
    for head in FM_HEADS:
        tab = sorted(n for n in REGISTRY if head in n)
        assert tab == [f"hidden_feat+{head}", f"icr_feat+{head}", f"lapeigvals_feat+{head}"]  # no tuned variant
        every += tab
        for n in tab:
            s = REGISTRY[n]
            assert s.gpu and s.group == "cross" and s.max_jobs == GPU_MAX_JOBS and axes(n)[1] == head
            X, y = _data(shapes[n.split("+")[0]])
            hp = {k: v[0] for k, v in resolve_grid(s, {}, n_layers=X.shape[1], X=X).items()}
            p = s.classifier(**hp, seed=0).fit(X, y).predict_proba(X)
            assert p.shape == (len(y),), n
    assert not any(s.gpu for n, s in REGISTRY.items() if n not in every)


def test_evaluate_only_splits_cpu_and_gpu():
    from hbench.stages.evaluate import selected

    assert selected("icr_probe", None, "cpu") and not selected("icr_probe", None, "gpu")
    for n in ("icr_feat+tabicl", "icr_feat+tabpfn"):
        assert selected(n, None, "gpu") and not selected(n, None, "cpu") and selected(n, None, "all")
        assert not selected(n, ["icr_probe"], "gpu")
    assert selected("icr_probe", None, "all")
    with pytest.raises(ValueError):
        selected("icr_probe", None, "tpu")


def test_fm_device_is_also_the_current_device(monkeypatch):
    """On a multi-GPU node each worker uses GPU pid % n and makes it the current device (job 5532143)."""
    import os

    import torch

    from hbench.pool.combos import _fm_device

    current = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: current.append(i))
    assert _fm_device() == f"cuda:{os.getpid() % 4}" and current == [os.getpid() % 4]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _fm_device() == "cpu" and len(current) == 1
