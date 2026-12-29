# Markdown Guidelines

- Use **absolute paths** instead of relative paths.

# Python Guidelines

- At the top of each file, include a **docstring** with simple instructions on how to run the code.
- When writing new code: preview existing code first, reuse existing modules where possible, and keep the new code’s style consistent with the codebase.
- Before running scripts: source `~/.zshrc` and activate conda env `dllm` (e.g. `conda activate ~/miniconda3/envs/dllm`).
- If `~/.zshrc` is absent, source `/apps/local/conda_init.sh` and activate the `dllm` environment.

# GPU and Slurm rules

- Agents must never run GPU workloads or allocate, launch or submit GPU jobs. Never execute `srun`, `salloc` or `sbatch`. Only provide the user with the exact `sbatch` commands for them to run.
- Keep login-node work lightweight and CPU-only. Prepare scripts, check syntax, run small CPU tests and analyze saved results locally.
- For now use Slurm partition `long` and QoS `gpu-12`. Request one node, one task, 24 CPUs per task, 64 GB host memory and a three-hour time limit for individual pilots. For grouped pilots on `long`, budget three hours per shard, up to nine hours. For the four short CSCC jobs use `cscc-gpu-p` with `cscc-gpu-qos`, one shard per job and one hour each. Request one GPU for standalone runs or two GPUs for two-checkpoint runs (one per checkpoint). Set explicit log paths and run from the worktree root.

# Research continuity

For work on the counterfactual decoding study, use the repository skill [dllm-research](/home/juan.guevara/naruto/dllm-counterfactual/.agents/skills/dllm-research/SKILL.md). If present, read [the local study ledger](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/STATUS.md) first. Update it when research progress, evidence or decisions change. Keep plans, findings and generated outputs local and keep the existing GPU restrictions in force.
