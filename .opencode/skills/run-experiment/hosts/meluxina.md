# meluxina

Checked 2026-12-02.

- SSH alias `meluxina` (login.lxp.lu:8822, user u101970). Login nodes are shared: no heavy work there.
- Scheduler: **SLURM**. Account `p201468`. GPU nodes: 4 × A100-40GB, exclusive; CPU nodes: 256
  threads, 480 GB, exclusive. QOS `short` (≤ 6 h, used for most stages), `default` (≤ 2 days,
  evaluate). `test`/`dev` allow one job only: array jobs stall there.
- Repo: `/mnt/tier2/users/u101970/hallucination-methodology` (HOME, 100 GiB / 100,000 files, nearly
  full: nothing large goes here).
- Everything large: `/project/home/p201468/u101970-halluc` (`HBENCH_BASE`): venv, uv cache, HF cache
  (models and datasets already downloaded), runs under `hbench/runs/`.
- Cluster env files in the repo: `slurm/cluster.meluxina-smoke.env`, `-full.env` (n = 1000),
  `-2k.env` (n = 2000, longer walltimes). Pick by experiment size; never edit them silently.
- Compute nodes are online (D58).

## Probe meaning

- `busy` when own jobs are pending with reason `AssocGrpGRESMinutes` / `AssocGrpCPUMinutes` (project
  quota spent for the period) or `QOSMaxJobsPerUserLimit`. New jobs would queue behind them.
- Check remaining budget: `sshare -U` (RawUsage vs share), or ask the user.

## Launch

From the repo on the login node:

```bash
cd /mnt/tier2/users/u101970/hallucination-methodology
CLUSTER_ENV=slurm/cluster.meluxina-full.env slurm/submit_all.sh configs/<cfg>.yaml [first-stage]
#   STOP_AFTER=<stage> to stop early; WITH_PARITY=1 to add parity jobs
```

`submit_all.sh` runs `uv sync --frozen` on the login node, then submits the stages with
`afterok` dependencies and prints the job IDs per stage: record them in the bead.
Logs: `slurm/logs/hb-<stage>-<run_id>-<jobid>_<task>.out`.

## Watch

`squeue --me -h -o "%i %j %T %M %R"`, and failures:
`sacct -X -n -j <ids> -o JobID%15,JobName%45,State%14,Elapsed,ExitCode`.
A failed array task can be resubmitted: every stage resumes by key.
