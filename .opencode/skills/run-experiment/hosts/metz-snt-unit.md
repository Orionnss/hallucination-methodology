# metz-snt-unit

Checked 2026-12-02.

- SSH alias `metz-snt-unit` (10.6.36.20:22, user csiouffi). Private address: reachable only on the
  university network or VPN. When `probe.sh` says `unreachable`, tell the user to connect the VPN.
- **Login shell is fish.** Remote commands must run under bash (`ssh host 'bash -s' <<'EOF' ...`
  or `bash -c '...'`); `for`/`$(...)` loops sent as plain ssh commands fail.
- **No SLURM.** Plain processes in `tmux` (no `screen`).
- **1 × RTX 4080 SUPER, 16 GB.** 28 CPU threads, 94 GB RAM. Disk: `/home` 3.7 TB, ~1.5 TB free.
- This is the step-4 development machine (PROPOSAL.md): repo at `~/projects/hallucination-methodology`
  (on 2026-12-02 at the initial commit 46f9342, far behind: pull before use, with approval), with the
  runs `local_e2e_001` and `gpu_smoke_001` under `runs/`. GitHub SSH works.
- HF cache `~/.cache/huggingface` (193 GB, token present) already holds every model of the
  experiments: gemma-3-12b-it, Qwen3-14B, Qwen3.8-27B, gemma-4-31B-it, gpt-oss-20b, R1-Distill-7B,
  Qwen3.5-9B, Qwen2.5-1.5B-Instruct and small test models. Internet: yes.

## What fits

16 GB is too small for the full experiment's GPU stages: Gemma-3-12B / Qwen3-14B in bf16 need
~24–29 GB, fp32 extraction twice that; the 27–31B judges in NF4 are ~16–18 GB. Use it for:
- small configs: `local_e2e.yaml` (Qwen2.5-1.5B), `gpu_smoke.yaml`, tests, debugging a stage;
- CPU stages (`aggregate`, `evaluate`, `report`, exact-match/containment labelling) when their
  inputs are on this disk — evaluate is CPU-only but long: lower `cv.n_jobs` to ≤ 28.
For a config that does not fit, the probe verdict `ok` is not enough: treat the host as failed
("GPU too small") and go to the next host.

## Env file

Create `slurm/cluster.metz-snt-unit.env` in the remote repo on first use (read by `launch_tmux.sh`):

```bash
HF_HOME=$HOME/.cache/huggingface
HF_DATASETS_CACHE=$HOME/.cache/hbench/datasets   # D38
UV_PYTHON_PREFERENCE=only-managed
TOKENIZERS_PARALLELISM=false
PYTORCH_ALLOC_CONF=expandable_segments:True
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Configs whose `output_dir` points at MeluXina need a copy `configs/<name>_metz.yaml` with
`output_dir: runs/` (tell the user).

## Launch / watch

As serval-meteor, with host `metz-snt-unit` and GPU `0`:
`scripts/launch_tmux.sh metz-snt-unit <config> 0 [first] [last]`; log in
`~/projects/hallucination-methodology/slurm/logs/hb-<config name>.log`.
