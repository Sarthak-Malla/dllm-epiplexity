# Markdown Guidelines

- Use **absolute paths** instead of relative paths.

# Python Guidelines

- At the top of each file, include a **docstring** with simple instructions on how to run the code.
- When writing new code: preview existing code first, reuse existing modules where possible, and keep the new code’s style consistent with the codebase.
- Source ~/.zshrc when present and activate the dllm Conda environment before running scripts. If ~/.zshrc is absent, load the Conda Bash hook directly. Keep login-node checks lightweight.

# Experiment and cluster rules

- Never set, read, pass, or use CUDA_VISIBLE_DEVICES under any circumstances.
- Agents must never run GPU commands or jobs, including nvidia-smi, salloc, sbatch and srun. Give the user the exact commands to execute. Writing a job script does not authorize executing it.
- Always document the work, settings, results, failures and next steps chronologically in /home/juan.guevara/naruto/dllm-linear-probe/experiments/linear_probe/README.md. Distinguish pending results from observations.
- The long partition uses QoS gpu-12 and permits six consecutive queued jobs. The cscc-gpu-p partition uses QoS cscc-gpu-qos and permits four queued jobs.
- Keep all Slurm scripts and their .conf configuration files under scripts/ or its subdirectories. Every Slurm shell script must print its configuration and effective overrides to the job .out and include srun nvidia-smi before the workload. Only the user runs these scripts.
- Always have simple unique job names for the sbatch
- Store linear-probe configurations in scripts/linear_probe/conf/ and Slurm launchers in scripts/linear_probe/slurms/. Keep tests in scripts/tests/.

## Slurm template

Use this header for every Slurm job. Replace the example job name with a short unique name. Adjust partition and QoS together or change the time limit when needed. Submit from the worktree root after creating .logs so Slurm can open both files before the script starts.

```bash
#!/bin/bash
#SBATCH --job-name=linear-probe
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
```
