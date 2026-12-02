#!/usr/bin/env bash
# Smoke test on 600 Gemma answers, then the threshold sweep on all answers of both generators.
set -euo pipefail
cd /mnt/tier2/users/u101970/hallucination-methodology
set -a; source slurm/cluster.meluxina-full.env; set +a
P="$UV_PROJECT_ENVIRONMENT/bin/python outputs/subject_neurons/subject_neurons.py"
$P --gens gemma-3-12b-it --limit 600 --perms 4 --reps 2 --tag smoke
$P --sweep --mode magnitude --q 0.99
$P --sweep --mode magnitude --q 0.95
$P --sweep --mode zscore --tau 1.0
