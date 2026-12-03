---
name: Run experiment
description: Launch or resume an hbench experiment (any pipeline stage) on a remote compute host, trying meluxina first, then metz-snt-unit, then serval-meteor. Use when the user asks to run, submit, launch, rerun or resume an experiment, a config or a pipeline stage, or asks where an experiment can run.
---

# Run an hbench experiment on a remote host

Hosts are tried **in this order**. Each has a file in `hosts/` with its facts (paths, scheduler,
limits, quirks). Read the file of a host before using it.

1. `meluxina`: SLURM, project p201468. Main host: all past runs and their data live here.
2. `metz-snt-unit`: 1 × RTX 4080 SUPER 16 GB, no SLURM, VPN needed. Only small configs and CPU stages fit.
3. `serval-meteor`: 4 × L40S 46 GB, **no SLURM**, shared with other users.

## Rules

- **One host per experiment.** Each stage reads the previous stages' outputs from the run directory
  on that host's disk and resumes by key there. Never split a run across hosts, and never move a
  partly done run, unless the user explicitly asks (then copy the whole run directory first).
  A run that already exists somewhere (`run_id` of the config) continues on that host: check
  MeluXina first, since past runs are there.
- **Check that the experiment fits** the host (GPU memory, disk, duration) using the host file's
  "What fits" / "Differences" notes. A host where it does not fit counts as failed, even with
  `verdict=ok`.
- **Ask before launching.** Submitting spends allocation or occupies shared GPUs. Before any
  `sbatch`, `submit_all.sh` or long-running command, show the user: host, config, stages, number of
  jobs/GPUs, walltimes or estimated duration, and why earlier hosts were skipped. Wait for approval.
- **Read-only probing needs no approval** (ssh, squeue, sinfo, nvidia-smi, df, git log).
- **Never** cancel or touch other users' processes, and never `scancel` jobs you did not submit in
  this task without asking.
- The repo on the remote must be at the same commit as the local `main` (or a commit the user
  names). If it is behind, tell the user; `git pull` on the remote only with their approval, and
  never when the remote has uncommitted changes.

## Workflow

1. **Identify the work**: config file(s), first stage, `STOP_AFTER`, whether the run exists already.
2. **Probe hosts in order**: `scripts/probe.sh <host>` (run locally; read-only, ~15 s per host).
   It prints `key=value` lines and a final `verdict=`:
   - `verdict=unreachable` / `verdict=broken` → hard failure: note the reason, try the next host.
   - `verdict=busy` (soft: pending jobs blocked by quota, GPUs used by others, low disk) → do **not**
     silently skip. Tell the user what is blocking and ask: wait on this host, or try the next one.
   - `verdict=ok` → use this host.
   Stop probing at the first `ok` that fits (or the first `busy` the user accepts).
3. **Prepare** on the chosen host (see its file): repo commit, `uv sync --frozen`, env file, disk.
4. **Propose the launch** (rule above) and wait for approval.
5. **Launch** with the host's method (`hosts/<host>.md`, section "Launch"): `slurm/submit_all.sh` on
   MeluXina, `scripts/launch_tmux.sh <host> ...` (run locally) on the hosts without SLURM.
6. **Track** in beads: one bead per launch, `bd create ... -s in_progress -l experiment,<host>` with
   host, config(s), job IDs or tmux session + log path, run directory and the "done" condition in
   the description. Then create a watcher with `tools.automation.create` (Code Mode):
   `trigger: {type: "every", every: "10 minutes"}`, `expires` a few days past the longest walltime,
   `action: {type: "prompt", ...}` (it posts to the current session). The prompt must be
   self-contained: host, bead ID, job IDs or tmux session and log, the exact read-only check
   commands (host file, "Watch"), and what to do: one short status line per check; on any failure
   tell the user prominently and add a note to the bead; when everything finished, check the outputs,
   close the bead (or leave it open with a note if something failed), delete the automation (found
   by its name via `tools.automation.list`) and summarise.
7. **On completion**: check outputs (`report/summary.md` under the run directory, or the labelset's
   `report/`), close the bead with a reason naming host and run, and give the user a short summary.
8. **W&B (D99, D100)**: every config has `tracking: {enabled: true}`, so `report` (and `seeds`) log the
   run automatically when they finish (key in `~/.netrc` on every host). A report job that FAILED
   after writing `report/summary.md` most likely failed at the W&B upload: log it again with
   `hbench track -c <config>`. Features are never uploaded. Put the W&B run URL (`https://wandb.ai/orionss/hbench/runs/<run_id>-<method>`)
   in the bead's close reason.

## If every host fails

Report each host's verdict and reason in a short table, and suggest the fix for each (e.g. "connect
to the university VPN for metz-snt-unit", "wait for the GPU-minutes quota to reset on MeluXina").
Do not invent another host.

## Keeping this skill current

When a probe or a launch teaches something durable (a new path, a limit, a failure mode, a
measured duration), update the host's file in `hosts/` and tell the user. A new host needs an entry
in `scripts/probe.sh` (repo and data paths) and a file in `hosts/`.
