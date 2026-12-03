#!/usr/bin/env bash
# Start hbench stages in a tmux session on a host without SLURM (serval-meteor, metz-snt-unit).
# Run locally, only after the user approved the launch.
# Usage: launch_tmux.sh <host> <config.yaml (repo-relative)> <gpu ids, e.g. 2,3> [first-stage] [last-stage]
# Stages run in order and stop at the first failure. Log: <repo>/slurm/logs/<session>.log, last line
# "ALL STAGES DONE ..." or "FAILED at stage <s> (exit <code>)".
# The remote login shell may be fish (metz-snt-unit): the runner is uploaded as a file and run with bash.
set -euo pipefail
HOST=${1:?host}; CONFIG=${2:?config}; GPUS=${3:?gpu ids}; FIRST=${4:-sample}; LAST=${5:-report}
REPO=/home/csiouffi/projects/hallucination-methodology   # same path on both hosts
NAME=hb-$(basename "$CONFIG" .yaml)
STAGES="sample generate judge aggregate extract evaluate report"
for s in "$FIRST" "$LAST"; do case " $STAGES " in *" $s "*) ;; *) echo "unknown stage $s" >&2; exit 2;; esac; done
SSH=(ssh -o BatchMode=yes "$HOST")

"${SSH[@]}" "tmux has-session -t $NAME" 2>/dev/null && { echo "tmux session $NAME already exists on $HOST" >&2; exit 1; }
"${SSH[@]}" "test -f $REPO/$CONFIG" || { echo "$CONFIG not found in $REPO on $HOST" >&2; exit 1; }

RUNNER=$(cat <<EOF
#!/usr/bin/env bash
cd $REPO || exit 1
LOG=slurm/logs/$NAME.log
set -a; [ -f slurm/cluster.$HOST.env ] && . slurm/cluster.$HOST.env; set +a
export CUDA_VISIBLE_DEVICES=$GPUS
echo "[\$(date -Is)] start $CONFIG on $HOST GPUs $GPUS, stages $FIRST..$LAST, commit \$(git rev-parse --short HEAD)" >> \$LOG
on=0
for s in $STAGES; do
  [ \$s = $FIRST ] && on=1
  [ \$on = 1 ] || continue
  echo "[\$(date -Is)] stage \$s" >> \$LOG
  uv run --frozen hbench \$s -c $CONFIG >> \$LOG 2>&1
  rc=\$?
  [ \$rc = 0 ] || { echo "FAILED at stage \$s (exit \$rc) \$(date -Is)" >> \$LOG; exit 1; }
  [ \$s = $LAST ] && break
done
echo "ALL STAGES DONE ($FIRST..$LAST) \$(date -Is)" >> \$LOG
EOF
)
"${SSH[@]}" "bash -c 'mkdir -p $REPO/slurm/logs && cat > $REPO/slurm/logs/$NAME.runner.sh'" <<<"$RUNNER"
"${SSH[@]}" "tmux new-session -d -s $NAME 'bash $REPO/slurm/logs/$NAME.runner.sh'"
echo "started tmux session $NAME on $HOST (GPUs $GPUS, stages $FIRST..$LAST)"
echo "log: $REPO/slurm/logs/$NAME.log"
