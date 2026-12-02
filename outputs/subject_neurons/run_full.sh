#!/usr/bin/env bash
# Full analysis: main setting (top 5% per layer) and strict check (top 1%), p = 0.8, k = 20.
set -euo pipefail
cd /mnt/tier2/users/u101970/hallucination-methodology
set -a; source slurm/cluster.meluxina-full.env; set +a
P="$UV_PROJECT_ENVIRONMENT/bin/python outputs/subject_neurons/subject_neurons.py"
$P --mode magnitude --q 0.95 --p 0.8 --k 20 --perms 200 --reps 10
$P --mode magnitude --q 0.99 --p 0.8 --k 20 --perms 200 --reps 10
