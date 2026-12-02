"""Run directory layout (PROPOSAL.md)."""

from __future__ import annotations

from pathlib import Path

from hbench.config import ExperimentCfg


class RunPaths:
    def __init__(self, cfg: ExperimentCfg):
        self.root = cfg.run_dir
        # Labels and everything computed from them (folds, metrics, predictions, report) live per
        # labelling method (D94); the judge labels keep the original layout.
        m = cfg.labelling.method
        self.label_root = self.root if m == "judges" else self.root / "labelsets" / m

    def samples(self, dataset: str) -> Path:
        return self.root / "samples" / f"{dataset}.parquet"

    def generations(self, generator: str, dataset: str) -> Path:
        return self.root / "generations" / generator / dataset

    def extra_samples(self, generator: str, dataset: str) -> Path:
        return self.root / "extra_samples" / generator / dataset

    def votes(self, judge: str, generator: str, dataset: str) -> Path:
        return self.root / "votes" / judge / generator / dataset

    def labels(self, generator: str, dataset: str) -> Path:
        return self.label_root / "labels" / generator / f"{dataset}.parquet"

    def label_stats(self) -> Path:
        return self.label_root / "labels" / "labelling_stats.parquet"

    def judge_labels(self, generator: str, dataset: str) -> Path:
        """The LLM-judge labels, whatever the labelling method (for agreement statistics)."""
        return self.root / "labels" / generator / f"{dataset}.parquet"

    def bleurt_scores(self, generator: str, dataset: str) -> Path:
        return self.root / "bleurt_scores" / generator / f"{dataset}.parquet"

    def report(self) -> Path:
        return self.label_root / "report"

    def features(self, generator: str, dataset: str) -> Path:
        return self.root / "features" / generator / dataset

    def folds(self, generator: str, dataset: str) -> Path:
        return self.label_root / "folds" / generator / f"{dataset}.parquet"

    def metrics(self, detector: str, generator: str, dataset: str) -> Path:
        return self.label_root / "metrics" / detector / generator / f"{dataset}.parquet"

    def predictions(self, detector: str, generator: str, dataset: str) -> Path:
        return self.label_root / "predictions" / detector / generator / f"{dataset}.parquet"
