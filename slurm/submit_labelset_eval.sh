#!/usr/bin/env bash
# Train and evaluate every detector on an alternative labelling (BLEURT D94, exact match D97, containment D98) for
# runs whose generations, features and labels already exist. Per config and generator: one CPU evaluate job for
# every CPU detector except charm+tuned (as the BLEURT runs), then one GPU job for charm+tuned (D96: its grid workers
# are spread over the 4 GPUs) and the GPU detectors (*+tabicl, *+tabpfn; D102, D103), then one report job per config once all
# evaluate jobs are done.
# Usage: slurm/submit_labelset_eval.sh configs/full_contains.yaml configs/full_seed1_exact.yaml ...
set -euo pipefail
cd "$(dirname "$0")/.."
export CLUSTER_ENV=${CLUSTER_ENV:-slurm/cluster.meluxina-full.env}
set -a; source "$CLUSTER_ENV"; set +a
ACC=${SLURM_ACCOUNT:-p201468}
GENS=(gemma-3-12b-it qwen3-14b)
ENVS="set -a; source $CLUSTER_ENV; set +a"
for c in "$@"; do
  tag=$(basename "$c" .yaml)
  dets=$(grep -oP '^\s*- \{name: \K[^,}]+(?=\})' "$c" | grep -v '^charm+tuned$' | sed 's/^/--detector /' | tr '\n' ' ')
  grep -q 'name: charm+tuned' "$c" && charmt=1 || charmt=0
  # GPU job: charm+tuned (D96) and the GPU detectors (*+tabicl, *+tabpfn; D102, D103; `--only gpu` selects them, none → no-op).
  gcmd=""
  [ $charmt = 1 ] && gcmd="uv run --frozen hbench evaluate -c $c --generator GEN --detector charm+tuned && "
  grep -qE '\+(tabicl|tabpfn)\}' "$c" && gcmd="${gcmd}uv run --frozen hbench evaluate -c $c --generator GEN $dets --only gpu && "
  deps=()
  for g in "${GENS[@]}"; do
    jc=$(sbatch --parsable -A "$ACC" -p cpu -q default -N1 -n1 -c256 --mem=480G -t 24:00:00 \
      -J "hb-eval-$tag-$g" -o "slurm/logs/eval-$tag-$g-%j.log" \
      --wrap "$ENVS; exec uv run --frozen hbench evaluate -c $c --generator $g $dets --only cpu")
    deps+=("$jc")
    if [ -n "$gcmd" ]; then
      jg=$(sbatch --parsable -A "$ACC" -p gpu -q default -N1 --gres=gpu:4 --cpus-per-task=128 --mem=480G -t 04:00:00 \
        -d "afterok:$jc" -J "hb-eval-gpu-$tag-$g" -o "slurm/logs/eval-gpu-$tag-$g-%j.log" \
        --wrap "$ENVS; ${gcmd//GEN/$g}true")
      deps+=("$jg")
    fi
  done
  jr=$(sbatch --parsable -A "$ACC" -p cpu -q short -N1 -n1 -c16 --mem=64G -t 01:00:00 \
    -d "afterok:$(IFS=:; echo "${deps[*]}")" -J "hb-report-$tag" -o "slurm/logs/report-$tag-%j.log" \
    --wrap "$ENVS; exec uv run --frozen hbench report -c $c")
  echo "$c: evaluate ${deps[*]} report $jr"
done
