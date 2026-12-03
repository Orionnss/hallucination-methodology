#!/usr/bin/env bash
# Read-only probe of a compute host for hbench. The remote login shell may be fish (metz-snt-unit):
# everything remote runs under `bash -s`.
# Run locally: probe.sh <meluxina|metz-snt-unit|serval-meteor>
# Prints key=value lines, then verdict=ok|busy|broken|unreachable and reason=...
# Changes nothing on the host.
set -uo pipefail
HOST=${1:?usage: probe.sh <host>}
MIN_DISK_GB=${MIN_DISK_GB:-60}

case $HOST in
  meluxina)      REPO=/mnt/tier2/users/u101970/hallucination-methodology; DATA=/project/home/p201468/u101970-halluc ;;
  serval-meteor|metz-snt-unit) REPO=/home/csiouffi/projects/hallucination-methodology; DATA=/home/csiouffi ;;
  *) echo "unknown host $HOST (add it to probe.sh and hosts/)" >&2; exit 2 ;;
esac

LOCAL_COMMIT=$(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)
echo "host=$HOST"
echo "local_commit=$LOCAL_COMMIT"

OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "REPO=$REPO DATA=$DATA bash -s" <<'EOF' 2>&1
echo "remote_hostname=$(hostname)"
if command -v sbatch >/dev/null 2>&1; then echo "scheduler=slurm"; else echo "scheduler=none"; fi
command -v uv >/dev/null 2>&1 && echo "uv=yes" || echo "uv=no"
if [ -d "$REPO/.git" ]; then
  echo "repo=$REPO"
  echo "repo_commit=$(git -C "$REPO" rev-parse --short HEAD)"
  echo "repo_dirty=$(git -C "$REPO" status --porcelain --untracked-files=no | wc -l)"
else
  echo "repo=missing ($REPO)"
fi
echo "disk_free_gb=$(df -BG --output=avail "$DATA" 2>/dev/null | tail -1 | tr -dc 0-9)"
if command -v sbatch >/dev/null 2>&1; then
  echo "own_jobs_running=$(squeue --me -h -t R | wc -l)"
  echo "own_jobs_pending=$(squeue --me -h -t PD | wc -l)"
  echo "pending_reasons=$(squeue --me -h -t PD -o %r | sort | uniq -c | awk '{printf "%s:%s ", $2, $1}')"
elif command -v nvidia-smi >/dev/null 2>&1; then
  total=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u | wc -l)
  free_ids=$(for u in $(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' '); do
               i=${u%%,*}; id=${u#*,}; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$id" || printf "%s," "$i"; done)
  echo "gpus=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c | sed 's/^ *//' | tr '\n' ';')"
  echo "gpus_total=$total"
  echo "gpus_busy=$busy"
  echo "gpus_free_ids=${free_ids%,}"
  echo "tmux_sessions=$(tmux ls -F '#S' 2>/dev/null | tr '\n' ' ')"
else
  echo "gpus_total=0"
fi
EOF
)
RC=$?
if [ $RC -eq 255 ]; then
  echo "ssh_error=$(echo "$OUT" | tail -1)"
  echo "verdict=unreachable"; echo "reason=ssh failed (VPN or network?)"; exit 0
fi
echo "$OUT"
get() { echo "$OUT" | sed -n "s/^$1=//p" | head -1; }

verdict=ok; reasons=()
[ "$(get uv)" = yes ] || { verdict=broken; reasons+=("uv not installed"); }
if [ "$(get scheduler)" = none ] && [ "$(get gpus_total)" = 0 ]; then verdict=broken; reasons+=("no SLURM and no GPU"); fi
if [ "$verdict" = ok ]; then
  disk=$(get disk_free_gb)
  [ -n "$disk" ] && [ "$disk" -lt "$MIN_DISK_GB" ] && { verdict=busy; reasons+=("only ${disk} GB free"); }
  if [ "$(get scheduler)" = slurm ]; then
    pr=$(get pending_reasons)
    echo "$pr" | grep -q -E 'AssocGrp.*Minutes|QOSMaxJobsPerUserLimit|AssocGrpGRES' && { verdict=busy; reasons+=("own jobs pending on quota: $pr"); }
  else
    [ -z "$(get gpus_free_ids)" ] && { verdict=busy; reasons+=("no free GPU"); }
  fi
  case $(get repo) in missing*) reasons+=("repo not cloned (setup needed)");; esac
  rc=$(get repo_commit)
  if [ -n "$rc" ] && [ "$rc" != "$LOCAL_COMMIT" ]; then
    # Only code differences matter (not beads/agent files). Paths that the pipeline runs.
    code=(src configs slurm tests pyproject.toml uv.lock .gitmodules third_party)
    if git -C "$(dirname "$0")" cat-file -e "$rc^{commit}" 2>/dev/null; then
      n=$(git -C "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" diff --name-only "$rc" HEAD -- "${code[@]}" | wc -l | tr -d ' ')
      [ "$n" != 0 ] && reasons+=("remote repo at $rc: $n code files differ from local $LOCAL_COMMIT")
    else
      reasons+=("remote repo at $rc, unknown locally (fetch?)")
    fi
  fi
  [ "$(get repo_dirty)" != "" ] && [ "$(get repo_dirty)" != 0 ] && reasons+=("remote repo has uncommitted changes")
fi
echo "verdict=$verdict"
r=""; for x in "${reasons[@]}"; do r+="${r:+; }$x"; done
echo "reason=${r:-none}"
