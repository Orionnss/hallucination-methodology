"""charm+tuned (D96): CHARM with learning rate × hidden size × dropout selected in the inner CV."""

import pandas as pd
import pytest

from hbench.pool.combos import axes, is_tuned
from hbench.pool.methods import charm
from hbench.pool.registry import get_detector


def test_registered_as_tuned_with_published_values_in_grid():
    spec = get_detector("charm+tuned")
    assert spec.group == "tuned" and spec.max_jobs is not None
    assert spec.extractor is charm.CharmGraph and spec.classifier is charm.CharmClassifier
    published = charm.load_config()
    for k, values in spec.default_grid.items():
        assert getattr(published, k) in values, k
    # The published detector is unchanged: no grid, no overrides.
    assert get_detector("charm").default_grid == {} and get_detector("charm").max_jobs is None
    # Not part of the feature × classifier grid, but a tuned variant.
    assert axes("charm+tuned") is None and is_tuned("charm+tuned")


def test_overrides_replace_config_values():
    c = charm.CharmClassifier(seed=0, learning_rate=1e-2, hidden_dim=64, dropout_rate=0.0)
    assert (c.args.learning_rate, c.args.hidden_dim, c.args.dropout_rate) == (1e-2, 64, 0.0)
    assert c.args.num_epochs == charm.load_config().num_epochs  # the rest stays as published
    assert charm.CharmClassifier(seed=0).args == charm.load_config()
    with pytest.raises(ValueError, match="no config value"):
        charm.CharmClassifier(seed=0, hiden_dim=8)


def test_report_section(tmp_path):
    from hbench.stages.report import charm_tuned_section

    cells = [("g", "d")]
    rows = [{"detector": det, "generator": "g", "dataset": "d", "repeat": 0, "fold": f, "auroc": a + 0.01 * f, "mcc": 0.3,
             "accuracy": 0.7, "precision": 0.7, "recall": 0.7, "f1": 0.7, "wacc": 0.7}
            for det, a in (("charm", 0.7), ("charm+tuned", 0.75)) for f in range(5)]
    m = pd.DataFrame(rows)
    assert charm_tuned_section(m[m["detector"] == "charm"], cells, tmp_path) == []
    md = "\n".join(charm_tuned_section(m, cells, tmp_path))
    assert "## CHARM, tuned" in md and "charm+tuned" in md
    assert (tmp_path / "charm_tuned_auroc.csv").exists()
