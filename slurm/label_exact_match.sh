#!/usr/bin/env bash
# Exact-match (D97) and containment (D98) labelling on one CPU node: no model, no GPU. For each run, `aggregate` with the
# *_exact.yaml / *_contains.yaml twin writes <run_dir>/labelsets/{exact_match,contains}/labels/ (labels + labelling_stats.parquet,
# including agreement with the judge labels). Generations must exist; nothing else is recomputed.
# Usage: slurm/label_exact_match.sh [config ...]   (default: all *_exact.yaml and *_contains.yaml configs)
set -euo pipefail
cd "$(dirname "$0")/.."
export CLUSTER_ENV=${CLUSTER_ENV:-slurm/cluster.meluxina-full.env}
set -a; source "$CLUSTER_ENV"; set +a
cfgs=("$@"); [ ${#cfgs[@]} -gt 0 ] || cfgs=(configs/*_exact.yaml configs/*_contains.yaml)
cmd="set -a; source $CLUSTER_ENV; set +a; for c in ${cfgs[*]}; do echo \"== \$c\"; uv run --frozen hbench aggregate -c \$c || exit 1; done"
sbatch --parsable -A "${SLURM_ACCOUNT:-p201468}" -p cpu -q short -N1 --cpus-per-task=16 --mem=64G -t 01:00:00 \
  -J hb-label-exact -o slurm/logs/label-exact-%j.log --wrap "$cmd"
