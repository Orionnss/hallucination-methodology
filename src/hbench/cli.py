"""CLI: one command per stage. Each stage reads from disk, writes to disk and can resume."""

from __future__ import annotations

from typing import Optional

import typer

from hbench.config import load_config
from hbench.provenance import save_run_provenance

app = typer.Typer(no_args_is_help=True, add_completion=False)

ConfigOpt = typer.Option(..., "--config", "-c", help="Experiment YAML")
NamesOpt = typer.Option(None, help="Restrict to these names (repeatable)")


@app.command()
def sample(config: str = ConfigOpt, dataset: Optional[list[str]] = NamesOpt) -> None:
    from hbench.stages import sample as st

    cfg = load_config(config)
    save_run_provenance(cfg, "sample")
    st.run(cfg, datasets=dataset)


@app.command()
def generate(config: str = ConfigOpt, generator: Optional[list[str]] = NamesOpt, dataset: Optional[list[str]] = NamesOpt) -> None:
    from hbench.stages import generate as st

    cfg = load_config(config)
    save_run_provenance(cfg, "generate")
    st.run(cfg, generators=generator, datasets=dataset)


@app.command()
def judge(
    config: str = ConfigOpt,
    judge: Optional[list[str]] = NamesOpt,
    generator: Optional[list[str]] = NamesOpt,
    dataset: Optional[list[str]] = NamesOpt,
) -> None:
    from hbench.stages import judge as st

    cfg = load_config(config)
    save_run_provenance(cfg, "judge")
    st.run(cfg, judges=judge, generators=generator, datasets=dataset)


@app.command()
def aggregate(config: str = ConfigOpt) -> None:
    from hbench.stages import aggregate as st

    cfg = load_config(config)
    save_run_provenance(cfg, "aggregate")
    print(st.run(cfg).to_string())


@app.command()
def bleurt(config: str = ConfigOpt, generator: Optional[list[str]] = NamesOpt, dataset: Optional[list[str]] = NamesOpt) -> None:
    """BLEURT scores of the answers against their references (D94; used when labelling.method = bleurt)."""
    from hbench.stages import bleurt as st

    cfg = load_config(config)
    save_run_provenance(cfg, "bleurt")
    st.run(cfg, generators=generator, datasets=dataset)


@app.command()
def extract(config: str = ConfigOpt, generator: Optional[list[str]] = NamesOpt, dataset: Optional[list[str]] = NamesOpt) -> None:
    from hbench.stages import extract as st

    cfg = load_config(config)
    save_run_provenance(cfg, "extract")
    st.run(cfg, generators=generator, datasets=dataset)


@app.command()
def evaluate(
    config: str = ConfigOpt,
    detector: Optional[list[str]] = NamesOpt,
    generator: Optional[list[str]] = NamesOpt,
    dataset: Optional[list[str]] = NamesOpt,
    only: str = typer.Option("all", help="all | cpu | gpu: only the detectors that run on CPU or on GPU nodes (D102)"),
) -> None:
    from hbench.stages import evaluate as st

    cfg = load_config(config)
    save_run_provenance(cfg, "evaluate")
    st.run(cfg, detectors=detector, generators=generator, datasets=dataset, only=only)


@app.command()
def report(config: str = ConfigOpt) -> None:
    from hbench.stages import report as st

    cfg = load_config(config)
    save_run_provenance(cfg, "report")
    print(st.run(cfg))


@app.command()
def seeds(
    config: list[str] = typer.Option(..., "--config", "-c", help="One experiment YAML per seed (repeatable)"),
    out: Optional[str] = typer.Option(None, help="Output directory (default: <output_dir>/<run_id of the lowest seed>_seeds[_<labelling method>])"),
) -> None:
    """Mean ± std over seeds of the per-run results (D91)."""
    from pathlib import Path

    from hbench.stages import seeds as st

    cfgs = [load_config(c) for c in config]
    out_dir = st.run(cfgs, _seeds_out(cfgs, out))
    print(out_dir)
    if min(cfgs, key=lambda c: c.seed).tracking.enabled:  # D99
        from hbench.tracking import log_seeds

        print(f"W&B run {log_seeds(cfgs, out_dir)}")


def _seeds_out(cfgs, out: Optional[str]):
    from pathlib import Path

    if out:
        return Path(out)
    first = min(cfgs, key=lambda c: c.seed)
    m = first.labelling.method
    return first.run_dir.parent / (f"{first.run_id}_seeds" + ("" if m == "judges" else f"_{m}"))


@app.command()
def track(
    config: list[str] = typer.Option(..., "--config", "-c", help="Experiment YAML (repeatable: one W&B run each)"),
) -> None:
    """Log finished runs to W&B (D99): config, metric tables and every run file except the features.
    Logs whatever `tracking.enabled` says; nothing is recomputed. Re-logging updates the same W&B run."""
    from hbench.tracking import log_run

    for c in config:
        print(f"{c}: W&B run {log_run(load_config(c))}")


@app.command("track-seeds")
def track_seeds(
    config: list[str] = typer.Option(..., "--config", "-c", help="One experiment YAML per seed (repeatable)"),
    out: Optional[str] = typer.Option(None, help="The seeds output directory (default: as `seeds`)"),
) -> None:
    """Log an existing `seeds` output directory to W&B (D99)."""
    from hbench.tracking import log_seeds

    cfgs = [load_config(c) for c in config]
    d = _seeds_out(cfgs, out)
    if not (d / "summary.md").exists():
        raise typer.BadParameter(f"{d} has no summary.md: run `hbench seeds` first")
    print(f"W&B run {log_seeds(cfgs, d)}")


@app.command("track-analysis")
def track_analysis(
    directory: str = typer.Argument(..., help="Analysis directory, e.g. outputs/ranking_impact"),
    name: Optional[str] = typer.Option(None, help="W&B run name (default: the directory name)"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Experiment YAML for the W&B project/entity and output_dir"),
) -> None:
    """Log an analysis directory (figures, tables, scripts) to W&B (D99)."""
    from pathlib import Path

    from hbench.tracking import log_analysis

    d = Path(directory)
    print(f"W&B run {log_analysis(d, name or d.resolve().name, load_config(config) if config else None)}")


@app.command()
def parity(
    config: str = ConfigOpt,
    method: str = typer.Option(..., help="lapeigvals | icr_probe | charm"),
    generator: str = typer.Option(...),
    dtype: str = typer.Option("float32", help="float32 | bfloat16"),
    n_parity: int = typer.Option(16),
) -> None:
    from hbench.stages import parity as st

    cfg = load_config(config)
    save_run_provenance(cfg, "parity")
    print(st.run(cfg, method, generator, dtype, n_parity))


@app.command()
def units(config: str = ConfigOpt, stage: str = typer.Option(..., help="generate | judge | extract | evaluate | evaluate-gpu | parity")) -> None:
    """Print one work unit per line (tab-separated names), for SLURM array jobs."""
    cfg = load_config(config)
    cells = [(g.name, d.name) for g in cfg.generators for d in cfg.datasets]
    if stage in ("generate", "extract"):
        rows = cells
    elif stage == "evaluate":  # datasets are pooled per generator (D92)
        rows = [(g.name,) for g in cfg.generators]
    elif stage == "evaluate-gpu":  # the GPU detectors (D102); no unit when the config has none
        from hbench.pool.registry import get_detector

        rows = [(g.name,) for g in cfg.generators] if any(get_detector(d.name).gpu for d in cfg.detectors) else []
    elif stage == "judge":
        rows = [(j.name, g, d) for j in cfg.judges for g, d in cells]
    elif stage == "parity":
        from hbench.stages.parity import METHODS

        methods = [d.name for d in cfg.detectors if d.name in METHODS]
        rows = [(m, g.name, dt) for m in methods for g in cfg.generators for dt in ("float32", "bfloat16")]
    else:
        raise typer.BadParameter(f"no array units for stage {stage!r}")
    for r in rows:
        print("\t".join(r))


if __name__ == "__main__":
    app()
