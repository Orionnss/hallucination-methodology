#!/usr/bin/env bash
# Human annotation tool (see tools/annotate.py). Light and interactive: fine on the login node.
#   tools/annotate.sh             annotate 100 answers (resumes where you stopped)
#   tools/annotate.sh --report    Cohen's κ vs the automatic labellings on what is annotated so far
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source slurm/cluster.meluxina-full.env; set +a
exec "$UV_PROJECT_ENVIRONMENT/bin/python" tools/annotate.py "$@"   # not `uv run`: skips its ~10 s environment check
