# Corrected seed, most confident candidate, at the baselines' settings

This reruns the method of W&B run `ye5zuxbf` (GSM8K 78.54%, block 64) with the prompt,
canvas, block size and token suppression of the existing native LLaDA-8B-Instruct baselines.
The method: corrected incoming seeds, N=4 candidates, entropy budget 2.0, no lookahead.

| Setting | Shots | Tokens / block | Suppression | Native baseline |
|---|---:|---:|---|---|
| `gsm8k_5shot` | 5 | 256 / 16 | none | 4 tokens per step: 893/1319 (67.70%), job 437570 |
| `gsm8k_0shot` | 0 | 256 / 16 | mask token | 1 token per step: 1032/1319 (78.24%), W&B `c7jdn52s` |
| `humaneval` | 0 | 768 / 768 | none | 2 tokens per step: 30/164 (18.29%), job 448908 |
| `humaneval_suppressed` | 0 | 768 / 768 | early end tokens | 2 tokens per step: 56/164 (34.15%), job 466207 |

The two GSM8K baselines use different prompts, so compare each run only with its own row.
The method chooses its own number of passes; `steps` is ignored. Passes and group sizes are
logged for every question, and the average is printed at the end of each job.

Quick check on four questions per setting, then the full runs:

```bash
sbatch --time=01:00:00 --export=ALL,MAXCONF_LIMIT=4 /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_gsm8k_block16.slurm.sh
sbatch --time=01:00:00 --export=ALL,MAXCONF_LIMIT=4 /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_humaneval_full_canvas.slurm.sh

sbatch /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_gsm8k_block16.slurm.sh
sbatch /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_humaneval_full_canvas.slurm.sh
```

Results go to
`/home/juan.guevara/naruto/dllm-maxconf/eval_results/path_selection/maxconf_baseline_match/`
and to the W&B group `maxconf-baseline-match` in project `dllm-selection-ensemble`.
If a job crashes while scoring, submit it again: the saved answers are reused.
Set `MAXCONF_RUN_TAG` to force a fresh run.
