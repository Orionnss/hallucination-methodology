# serval-meteor

Checked 2026-12-02.

- SSH alias `serval-meteor` (meteor.uni.lux:7822, user csiouffi). Internet access: yes (Hugging Face reachable).
- **No SLURM.** Runs are plain processes in a `tmux` session. The machine is **shared**: on
  2026-12-02 another user had 2 of the 4 GPUs at ~95 % load. Use only GPUs with no process on them.
- GPUs: 4 × NVIDIA L40S, 46 GB each. 80 CPU threads, 503 GB RAM.
- Disk: `/home` is 11 TB but **98 % full (~209 GB free)**; `/` has ~208 GB free. A full n = 1000 run
  needs ~26 GB of features plus generations; check `df -h ~` before launching and stop if under ~60 GB.
- HF cache: `~/.cache/huggingface` (141 GB already there; reuse it). uv at `/usr/local/bin/uv`,
  system Python 3.12.3 (use a uv-managed Python, as on MeluXina: gpt-oss MXFP4 kernels need Python.h).
- Repo: **not cloned yet** (`~/projects/` holds other projects). First use, with approval:
  GitHub SSH on port 22 is blocked here, port 443 works (key authenticated as Orionnss):
  `git clone ssh://git@ssh.github.com:443/Orionnss/hallucination-methodology.git ~/projects/hallucination-methodology`,
  then `git submodule update --init` (the submodules use github.com URLs: if they time out, set
  `git config --global url."ssh://git@ssh.github.com:443/".insteadOf "git@github.com:"` with the
  user's approval) and `uv sync --frozen`.
- Hugging Face token present (`~/.cache/huggingface/token`). Cached models include gemma-3-12b-it;
  Qwen3-14B and the judges are not cached yet (first run downloads them; check disk).
- Login shell bash.

## Differences from MeluXina that matter

- 46 GB per GPU instead of 4 × 40 GB per node: one bf16 12B/14B generator fits on one GPU; fp32
  extraction or 27–31B judges need 2 GPUs (bnb4 judges fit on one). Set `CUDA_VISIBLE_DEVICES` to
  the free GPUs; with more than one visible, models spread over them (D84).
- Stages run one after another (no array parallelism); estimate several times the MeluXina wall time.
- `extraction.reduce_device: model` (as in `full.yaml`) is fine here.

## Env file

Create `slurm/cluster.serval-meteor.env` in the remote repo on first use (read by `launch_tmux.sh`;
nothing SLURM-specific is needed):

```bash
HF_HOME=$HOME/.cache/huggingface
HF_DATASETS_CACHE=$HOME/.cache/hbench/datasets   # D38
UV_PYTHON_PREFERENCE=only-managed
TOKENIZERS_PARALLELISM=false
PYTORCH_ALLOC_CONF=expandable_segments:True
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

The config's `output_dir` points at MeluXina's project space: copy the config to
`configs/<name>_meteor.yaml` with `output_dir: /home/csiouffi/projects/hallucination-methodology/runs`
(or another path with enough space) and tell the user.

## Launch

From the Mac, after approval:

```bash
.opencode/skills/run-experiment/scripts/launch_tmux.sh serval-meteor <config.yaml> <free gpu ids, e.g. 2,3> [first-stage] [last-stage]
```

It uploads a runner to `slurm/logs/hb-<config name>.runner.sh` and starts tmux session
`hb-<config name>`, running the stages in order (sample … report, or the requested range); it stops
at the first failure and logs to `slurm/logs/hb-<config name>.log` in the remote repo.
Take the GPU ids from the probe's `gpus_free_ids`, re-checked just before launching.

## Watch

`ssh serval-meteor 'tmux has-session -t hb-<name> && echo running; tail -3 ~/projects/hallucination-methodology/slurm/logs/hb-<name>.log'`.
The log ends with `ALL STAGES DONE` or `FAILED at stage <s> (exit <code>)`. A failed run is resumed
by relaunching from that stage: every stage resumes by key.
