"""Feature × classifier cross-product (DECISIONS.md D89) and its tuned variants (D90).

A combination = a *view* of one stored feature (the feature-specific selection that each published
method does before its classifier) followed by a *head* (the classifier of a published method, run
unchanged on a 2-D input). The three vector features and the three published vector classifiers give
a 3 × 3 grid. The diagonal is the published detectors themselves (lapeigvals, icr_probe,
saplma_reimpl); a combination on the diagonal gives the same predictions as the published detector
(tests/test_combos.py). Only the off-diagonal combinations are registered as new detectors.
CHARM stays outside the grid: its graph is summarised inside its GNN, so its stored feature has no
fixed size and its classifier needs a graph (D89).

Views (selection hyperparameters are chosen in the inner CV, as in the published detectors):
- lapeigvals_feat: top-k Laplacian eigenvalues [L, H, 100] → k ∈ {5, 10, 25, 50, 100} (≤ shortest
  sequence) × layer ∈ {all, each}, flattened (D70, D77).
- icr_feat: per-layer mean ICR score [L], all layers (no selection).
- hidden_feat: last-answer-token hidden state [L, d] → one layer, chosen in the inner CV (D12).
Heads (their own preprocessing kept):
- pca_lr: lapeigvals' PCA(512) + balanced logistic regression (D70).
- icr_mlp: ICR's `ICRProbe` MLP with our training loop from their paper (D68).
- saplma_mlp: SAPLMA's 256-128-64 MLP, inputs standardised in the training fold (D81).
- tabicl: TabICL, a pretrained tabular foundation model at its defaults (not a published detector's
  classifier; one detector per view, group "cross", run on GPU nodes; D102).
- tabpfn: TabPFN v2, another one, set up identically (D103).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import numpy as np


# ---------- views ----------


@dataclass(frozen=True)
class View:
    name: str
    extractor: Callable[[], Any]
    default_grid: dict[str, Any]
    adjust_grid: Callable[[dict, np.ndarray], dict] | None
    apply: Callable[..., np.ndarray]  # (X, **params) → [N, p]


def _lap_apply(X: np.ndarray, k: int, layer: str | int = "all") -> np.ndarray:
    """The selection of LapEigvalsLR._features: top-k per head, all layers or one, flattened."""
    Z = X[:, :, :, :k] if layer == "all" else X[:, int(layer) : int(layer) + 1, :, :k]
    Z = Z.reshape(len(Z), -1)
    if np.isnan(Z).any():
        raise ValueError(f"k = {k} exceeds the sequence length of some samples")
    return Z


def _flat_apply(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


def _layer_apply(X: np.ndarray, layer: int) -> np.ndarray:
    return X[:, int(layer)]


def _views() -> dict[str, View]:
    from hbench.pool.methods import icr_probe, lapeigvals, saplma_reimpl

    return {
        "lapeigvals_feat": View("lapeigvals_feat", lapeigvals.LapEigvalsExtractor, {"k": lapeigvals.TOP_K_GRID, "layer": "all_and_each"},
                                lapeigvals.adjust_grid, _lap_apply),
        "icr_feat": View("icr_feat", icr_probe.ICRFeature, {}, None, _flat_apply),
        "hidden_feat": View("hidden_feat", saplma_reimpl.SaplmaReimplFeature, {"layer": "all"}, None, _layer_apply),
    }


# ---------- heads: the published classifiers on a 2-D input ----------


class _PcaLR:
    def __init__(self, seed: int, pca_dim: int = 512):
        self.seed, self.pca_dim = seed, pca_dim

    def fit(self, Z, y):
        from hbench.pool.methods.lapeigvals import LapEigvalsLR

        self.m = LapEigvalsLR(k=Z.shape[1], layer="all", pca_dim=self.pca_dim, seed=self.seed).fit(Z[:, None, None, :], y)
        return self

    def predict_proba(self, Z):
        return self.m.predict_proba(Z[:, None, None, :])


class _IcrMLP:
    def __init__(self, seed: int, lr: float = 5e-4, epochs: int = 50):
        self.seed, self.lr, self.epochs = seed, lr, epochs

    def fit(self, Z, y):
        from hbench.pool.methods.icr_probe import ICRProbeClassifier

        self.m = ICRProbeClassifier(seed=self.seed, lr=self.lr, epochs=self.epochs).fit(Z, y)
        return self

    def predict_proba(self, Z):
        return self.m.predict_proba(Z)


class _SaplmaMLP:
    def __init__(self, seed: int, lr: float = 1e-3, epochs: int = 5):
        self.seed, self.lr, self.epochs = seed, lr, epochs

    def fit(self, Z, y):
        from hbench.pool.methods.saplma_reimpl import SaplmaReimplMLP

        self.m = SaplmaReimplMLP(layer=0, seed=self.seed, lr=self.lr, epochs=self.epochs).fit(Z[:, None, :], y)
        return self

    def predict_proba(self, Z):
        return self.m.predict_proba(Z[:, None, :])


def _fm_device() -> str:
    """One GPU per inner-CV worker process, spread over the node's GPUs as for CHARM (D96); CPU without CUDA.
    The chosen GPU is also made the process's current device: TabICL's memory check calls
    torch.cuda.synchronize() / empty_cache() without a device, i.e. on the current one, and a model on
    another GPU then fails with "illegal memory access" (MeluXina job 5532143, D102)."""
    import os

    import torch

    if not torch.cuda.is_available():
        return "cpu"
    i = os.getpid() % torch.cuda.device_count()
    torch.cuda.set_device(i)
    return f"cuda:{i}"


class _TabularFM:
    """A pretrained tabular foundation model that classifies by in-context learning, so nothing is
    trained or tuned (its defaults). Inputs wider than `max_features` are reduced by StandardScaler +
    PCA fitted on the training fold, identically for every such head (D102, D103)."""

    def __init__(self, seed: int, max_features: int = 256, n_estimators: int = 8):
        self.seed, self.max_features, self.n_estimators = seed, max_features, n_estimators

    def _model(self):
        raise NotImplementedError

    def _reduce(self, Z):
        Z = np.asarray(Z, dtype=np.float32)
        return Z if self.reducer is None else self.reducer.transform(Z).astype(np.float32)

    def fit(self, Z, y):
        from sklearn.decomposition import PCA
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        Z = np.asarray(Z, dtype=np.float32)
        self.reducer = None
        if Z.shape[1] > self.max_features:
            self.reducer = make_pipeline(StandardScaler(), PCA(n_components=min(self.max_features, len(Z)), random_state=self.seed)).fit(Z)
        self.m = self._model()
        self.m.fit(self._reduce(Z), np.asarray(y))
        return self

    def predict_proba(self, Z):
        return self.m.predict_proba(self._reduce(Z))[:, list(self.m.classes_).index(1)]


class _TabICL(_TabularFM):
    """TabICL (Qu et al., 2025; soda-inria/tabicl 2.2.1, TabICLv2 checkpoint; D102), 8 estimators (its
    default). Cost grows about linearly with the width (one fit + prediction on ~1,600 + 800 rows: 0.5 s
    at 48 features, 1.8 s at 256, 42 s at 5,120 on one GPU; 35 s / 134 s on one CPU thread)."""

    def _model(self):
        from tabicl import TabICLClassifier

        return TabICLClassifier(n_estimators=self.n_estimators, random_state=self.seed, device=_fm_device(), verbose=False)


class _TabPFN(_TabularFM):
    """TabPFN v2 (Hollmann et al., 2025; PriorLabs tabpfn 10.3.0, v2 classifier checkpoint
    `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, the package's v2 default; D103), with the package's
    v2 defaults; 8 estimators, as `n_estimators="auto"` resolves for v2 at ≤ 500 features. v2 rather
    than 3.5: no licence gate, and the version of the prior work (Belikova et al., SIGIR 2025). One fit +
    prediction on 1,600 + 800 rows: 5.2 s, 2.7 GiB at 256 features on an RTX 4080."""

    def _model(self):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, n_estimators=self.n_estimators, random_state=self.seed,
                                                           device=_fm_device())


HEADS: dict[str, type] = {"pca_lr": _PcaLR, "icr_mlp": _IcrMLP, "saplma_mlp": _SaplmaMLP, "tabicl": _TabICL, "tabpfn": _TabPFN}
GPU_HEADS = {"tabicl", "tabpfn"}  # their detectors run on GPU nodes (D102): DetectorSpec.gpu, `evaluate --only gpu`
GPU_MAX_JOBS = 8  # inner-CV workers per GPU node: 2 per A100-40GB (peak ~10-12 GiB each at 256 features)

# Tuned variants (D90): classifier hyperparameters selected in the inner CV, jointly with the view's
# own grid. Each grid contains the published value (PCA 512; ICR lr 5e-4, 50 epochs; SAPLMA lr 1e-3,
# 5 epochs), the defaults of the heads above. A head with an empty grid gets no tuned variant (TabICL, TabPFN: D102, D103).
HEAD_GRIDS: dict[str, dict[str, list]] = {
    "pca_lr": {"pca_dim": [8, 16, 32, 64, 128, 256, 512]},  # 8, 16 added in D93
    "icr_mlp": {"lr": [1e-4, 5e-4, 1e-3], "epochs": [25, 50, 100]},
    "saplma_mlp": {"lr": [1e-4, 1e-3, 1e-2], "epochs": [5, 20, 50]},
    "tabicl": {},
    "tabpfn": {},
}
TUNED = "tuned"

# The diagonal: published detector ↔ (view, head).
PUBLISHED = {"lapeigvals": ("lapeigvals_feat", "pca_lr"), "icr_probe": ("icr_feat", "icr_mlp"), "saplma_reimpl": ("hidden_feat", "saplma_mlp")}


class ComboClassifier:
    """View then head. `params` = the view's grid values (k, layer) and, for a tuned variant, the
    head's (pca_dim, lr, epochs); the names do not overlap."""

    def __init__(self, view: View, head: str, seed: int = 0, **params):
        self.view, self.head, self.seed = view, head, seed
        self.head_params = {k: v for k, v in params.items() if k in HEAD_GRIDS[head]}
        self.view_params = {k: v for k, v in params.items() if k not in HEAD_GRIDS[head]}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ComboClassifier":
        self.h = HEADS[self.head](self.seed, **self.head_params).fit(self.view.apply(X, **self.view_params), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.h.predict_proba(self.view.apply(X, **self.view_params))


def combo_name(view: str, head: str, tuned: bool = False) -> str:
    return f"{view}+{head}" + (f"+{TUNED}" if tuned else "")


def axes(name: str) -> tuple[str, str] | None:
    """(view, head) of a grid detector, published (diagonal), combination or tuned; None otherwise."""
    if name in PUBLISHED:
        return PUBLISHED[name]
    parts = name.split("+")
    if len(parts) in (2, 3) and parts[1] in HEADS:
        return parts[0], parts[1]
    return None


def is_tuned(name: str) -> bool:
    return name.endswith(f"+{TUNED}")


def register(registry: dict, spec_cls) -> None:
    """Registers the off-diagonal combinations with the published classifier settings (group
    "cross", D89), the 9 published-head combinations with tuned classifier settings (group "tuned",
    D90), and each view with TabICL and with TabPFN at their defaults (group "cross", GPU, D102, D103)."""
    views = _views()
    diagonal = set(PUBLISHED.values())
    for vname, view in views.items():
        for head in HEADS:
            clf = partial(ComboClassifier, view, head)
            gpu = {"gpu": True, "max_jobs": GPU_MAX_JOBS} if head in GPU_HEADS else {}
            if (vname, head) not in diagonal:
                name = combo_name(vname, head)
                registry[name] = spec_cls(name, view.extractor, clf, dict(view.default_grid), adjust_grid=view.adjust_grid, group="cross", **gpu)
            if not HEAD_GRIDS[head]:
                continue
            name = combo_name(vname, head, tuned=True)
            registry[name] = spec_cls(name, view.extractor, clf, {**view.default_grid, **HEAD_GRIDS[head]},
                                      adjust_grid=view.adjust_grid, group="tuned")
