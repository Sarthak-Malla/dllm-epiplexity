# TSE on GSM8K

The same-checkpoint study evaluates one LLaDA checkpoint under two prompts with an
identical generated continuation and mask pattern. TSE experiments use
non-blockwise MDLM. The block size equals the full continuation length. At
each step, the MDLM schedule sets how many tokens to commit, and the sampler
ranks all remaining masked positions across the canvas. The sampler averages
the two softmax distributions at corresponding continuation offsets and
greedily commits the selected proposals.
The mask token is suppressed in every arm. Sampling temperature is zero.
The two optional temperatures scale the softmax distributions.

Choose the position scores and the committed token values independently
through `position_source` and `token_source`. Each accepts `a`, `b`, or
`fused`. The defaults mix the views equally. `alpha` is the weight of A.

| Arm | `position_source` | `token_source` |
| --- | --- | --- |
| Prompt A alone | `a` | `a` |
| Prompt B alone | `b` | `b` |
| Value fusion | `a` | `fused` |
| Position fusion | `fused` | `a` |
| Both fused | `fused` | `fused` |

## Slurm pilot

Run the commands below from the cluster. The launcher requests one GPU and
uses the `dllm` environment and the evaluation harness pinned in this
worktree. All arms use the same seed, demonstrations, answer scorer, and
transfer schedule.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
mkdir -p .logs
sbatch "$PWD/scripts/tse/gsm8k_slurm.sh" full_fusion 20
```

To run all nine arms in **two Slurm jobs**, submit the prompt and control
groups. Each job uses one Slurm task and runs its arms sequentially on one
GPU. If an arm fails, the launcher attempts the remaining arms and reports
a failed job at the end.

```bash
sbatch "$PWD/scripts/tse/gsm8k_slurm.sh" prompt_arms 20
sbatch "$PWD/scripts/tse/gsm8k_slurm.sh" control_arms 20
```

Use `full` in place of `20` for the entire benchmark. Set the Slurm time
limit to cover the total runtime of all arms in the group. If individual
Slurm tasks are available, `sbatch --array=0-8` runs each arm separately.

| Array index | Arm | Settings |
| --- | --- | --- |
| 0 | `prompt_a` | Prompt A alone |
| 1 | `prompt_b` | Prompt B alone |
| 2 | `value_fusion` | A positions, fused values |
| 3 | `position_fusion` | Fused positions, A values |
| 4 | `full_fusion` | Fused positions and values |
| 5 | `identical_single` | Native chat prompt alone at softmax temperature 1.0 |
| 6 | `identical_fusion` | Same prompt and temperature in both views |
| 7 | `temperature_single` | Native chat prompt alone at softmax temperature 0.7 |
| 8 | `temperature_fusion` | Native chat prompt at temperatures 1.0 and 0.7 |

The prompt arms prepend their instructions to the final user turn. The four
controls use the unmodified chat prompt. Fusion evaluates both active views
separately at each step, including when the prompts and checkpoint match.

Print any arm's command from the login node using
`bash "$PWD/scripts/tse/gsm8k_slurm.sh" --dry-run full_fusion 20`.
Each job saves its results and per-question logs under
`$PWD/.logs/tse-gsm8k/<arm>/<job-id>`. Compare the saved
`exact_match,flexible-extract` grades by document ID.

## GSM8K disagreement and correctness study

The study tests whether disagreement early in decoding predicts when full
fusion fixes or breaks a GSM8K answer. The three arms use the same LLaDA
checkpoint and run in parallel, one GPU per arm. Fusion evaluates A and B in
sequence within each step and mixes their full probability distributions.

The doc IDs 0–19 are the instrumentation pilot. The full study reruns all
1,319 questions, with a separate comparison on the 1,299 non-pilot questions.
Each step belongs to a 10-point band based on how much of the canvas is
filled before its commit. The first band (0–10% filled) defines early
disagreement and the last band (90–100% filled) defines late disagreement.
The pilot fixes the early JSD bin boundaries for the main run. The
manifest records the cached model snapshot, code and harness revisions,
study file hashes, and question IDs. Each arm also records its exact command.

### Run the pilot

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
if [[ -f /home/juan.guevara/.zshrc ]]; then source /home/juan.guevara/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm

pilot=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot-full-canvas
observer=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_study.py
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_slurm.sh

python "$observer" prepare "$pilot"
python "$observer" check "$pilot"
TSE_STUDY_DIR="$pilot" sbatch --array=0,1,4%3 --time=03:00:00 "$launcher" full
```

The Slurm tasks publish paired plots and metrics about every 30 seconds.
One live task holds the reporting lock at a time. Another task can take
over the same W&B run when it finishes, and the last task checks the
final coverage. W&B uses the job's credentials, `WANDB_PROJECT` (default
`dllm-ensemble`), and optional `WANDB_ENTITY`. Set `TSE_WANDB=0` at submission
for local-only reporting. W&B failures leave the local response logs, plots,
and summary available.

After the jobs finish, `python "$observer" watch "$pilot" --once` rebuilds
both plots and the summary. Add `--wandb` to publish that snapshot.

After all three pilot arms exit successfully and the plots are visible,
prepare and submit the main run from the same shell:

```bash
study=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k
python "$observer" prepare "$study" --from-pilot "$pilot" --include-pilot
TSE_STUDY_DIR="$study" sbatch --array=0,1,4%3 --time=07:00:00 "$launcher" full
```

Use a new directory for a fresh attempt. The pilot and main manifests pin
the same generation code, checkpoint, and scorer. You can adjust Slurm scheduling directives such as
partition, QoS, time limit, and node exclusions without changing the
launcher behavior recorded by the manifest. Each arm records its node, runs
`nvidia-smi` directly in the allocation with a 15-second timeout, and checks
CUDA before loading LLaDA. It reads GSM8K from the local cache. An arm exits
with status 124 if it goes five minutes without writing a question result.
A final comparison requires every manifest question and a successful
scoring verification from each arm.

### Read the outputs

- **Arm `questions.jsonl`.** One flushed row per completed question contains
  the full scored response (including any written reasoning), extracted
  answers, both exact-match grades, document ID and hash, generation time,
  and a trace for prompt A. Normal lm-eval sample and metrics files remain
  the final cross-check.
- **A’s trace.** Each step uses the same partially filled continuation under
  both prompts before A’s normal commit. It records the remaining masks,
  fill fraction, 10% stage, mean full-vocabulary JSD in nats, top-token disagreement,
  and counts of fusion positions added or removed and token changes at
  jointly chosen positions. It also records the coarsened JSD over the union
  of each view’s top 32 tokens plus one shared tail bucket, the retained mass,
  and fusion commits whose token is outside the union.
- **Token diagnostics.** Up to four changed positions per step on the pilot
  and the first 10 main questions include each view’s top 32 token IDs and
  probabilities, tail mass, proposal, and commit decision. Full distributions
  are reduced on the GPU and are never written to disk. Responses and token
  diagnostics stay local.
- **`decoding_disagreement.png`.** For each baseline, plot full and top-32
  mean JSD, top-token disagreement, and fusion commit changes in ten progress
  stages. Group by whether fusion fixed, broke, or left the final grade
  unchanged. Commit changes show the fraction of fusion commits made at a
  different position or using a different token at a position both chose.
  Average steps within each question and stage before averaging across questions.
- **`fusion_outcomes.png` and `summary.json`.** Bin questions by the mean
  full JSD of the 0–10% stage on A’s trajectory. Show fixes, breaks, sample
  counts, and final paired bootstrap intervals for net gain against each
  baseline. The summary includes top-32 JSD shortfall and the rate of fusion
  commits outside the top-32 union. Flexible exact match is the main grade,
  with strict exact match available as a secondary check. The final full-run
  summary also gives per-bin and overall comparisons on the non-pilot questions.

## Cross-checkpoint comparison

Use the verified full-canvas LLaDA-8B-Instruct run as the A baseline.
The new arms run LLaDA-1.5 alone and fuse the two checkpoints with the same
prompt, `Solve step by step.` Fusion places A and B on separate GPUs in one
process and averages their softmax probabilities on A's GPU. Standalone B uses one GPU and the
LLaDA-1.5 checkpoint at revision `84346fd91ba60252d260022201ad6fc5a3468fb2`.

Prepare and submit the two-question smoke study first. Use the same environment
setup as the full-canvas comparison above, and cache the pinned LLaDA-1.5
weights before preparing either study.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
baseline=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k
observer=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_study.py
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_slurm.sh
smoke=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-smoke
study=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-full-gsm8k

python "$observer" prepare "$smoke" --reuse-baseline "$baseline" --smoke
TSE_STUDY_DIR="$smoke" sbatch --gres=gpu:1 --time=00:20:00 "$launcher" prompt_b full
TSE_STUDY_DIR="$smoke" sbatch --gres=gpu:2 --time=00:20:00 "$launcher" full_fusion full
```

After the smoke study verifies both arms, submit the full comparison.

```bash
python "$observer" prepare "$study" --reuse-baseline "$baseline"
TSE_STUDY_DIR="$study" sbatch --gres=gpu:1 --time=07:00:00 "$launcher" prompt_b full
TSE_STUDY_DIR="$study" sbatch --gres=gpu:2 --time=07:00:00 "$launcher" full_fusion full
```

`full_fusion` records disagreement on its own trajectory. The first 20
questions set the early JSD bin boundaries. The final plots use the other
1,299 questions, and `summary.json` includes paired scores for the entire
test set. The archived A scores are copied and paired by document ID and hash.

## Early-only and late-only fusion

These arms reuse the prompts, checkpoint snapshots, and generation settings
from a completed full GSM8K study. A step is early when less than 10% of the
canvas is filled before it commits. With the 256-token canvas and 64-step
schedule, early-only fusion uses both views for steps 0–6 and late-only
fusion uses both for steps 7–63. Outside its fusion window, each arm uses A
for both positions and tokens and skips B's forward pass.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
if [[ -f /home/juan.guevara/.zshrc ]]; then source /home/juan.guevara/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
studies=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study
observer=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_study.py
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_slurm.sh

# Prepare only if these study directories do not already exist.
python "$observer" prepare "$studies/prompt-fusion-windows" --fusion-windows-from "$studies/main-full-gsm8k"
python "$observer" prepare "$studies/checkpoint-fusion-windows" --fusion-windows-from "$studies/cross-checkpoint-full-gsm8k"

for arm in early_fusion late_fusion; do
    TSE_STUDY_DIR="$studies/prompt-fusion-windows" sbatch --partition=cscc-gpu-p --qos=cscc-gpu-qos --gres=gpu:1 --time=07:00:00 "$launcher" "$arm" full
    TSE_STUDY_DIR="$studies/checkpoint-fusion-windows" sbatch --partition=cscc-gpu-p --qos=cscc-gpu-qos --gres=gpu:2 --time=07:00:00 "$launcher" "$arm" full
done
```

Check an existing manifest with `python "$observer" check "$studies/prompt-fusion-windows"`
or the equivalent checkpoint path. Each arm streams grades and actual commit
positions and token IDs to `questions.jsonl`. JSD and fusion-versus-A proposal
differences are recorded during the active window. The local `summary.json`
tracks coverage, second-view passes, both graders, and paired fixes and breaks
against the archived standalone A and full fusion. When both arms verify all
questions, `window_trajectories.png` shows disagreement and position changes
for fixes, breaks, and unchanged grades relative to A.

Rebuild the local report with
`python "$observer" watch "$studies/prompt-fusion-windows" --once`
or the corresponding checkpoint directory.

## Equal-budget fusion windows on Slurm

The four arms fuse in adjacent quarters of decoding, starting at 0%, 25%,
50%, and 75%. Preparation rounds the shared boundaries to the nearest
step, with half steps rounded up, so every decoding step belongs to exactly
one window. Use a step count divisible by four for identical forward-pass
budgets. Other step counts produce windows whose widths differ by at most
one pass. At 64 steps the windows are 0–15, 16–31, 32–47, and 48–63.
At 80 steps they are 0–19, 20–39, 40–59, and 60–79. The manifest records
both the percentage ranges and the resolved step intervals.

Each arm uses A at every other step and evaluates all 1,319 questions.
With the archived step count, the reports reuse the standalone and
full-fusion answers. Set `--steps 80` at preparation to scale the windows
and add standalone A and full fusion at 80 steps as matched controls.

Use the isolated worktree and its pinned evaluation-harness revision. For a
repeat, prepare fresh directories so each attempt has its own manifest, job
logs, results, and plots.

```bash
cd /home/juan.guevara/naruto/tse-gsm8k-window-sweep
if [[ -f /home/juan.guevara/.zshrc ]]; then source /home/juan.guevara/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
archive=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study
studies=/home/juan.guevara/naruto/tse-gsm8k-window-sweep/.logs/tse-study
observer=/home/juan.guevara/naruto/tse-gsm8k-window-sweep/scripts/tse/gsm8k_study.py
launcher=/home/juan.guevara/naruto/tse-gsm8k-window-sweep/scripts/tse/gsm8k_window_sweep_slurm.sh

# Prepare only when the named directories do not already exist.
python "$observer" prepare "$studies/prompt-window-sweep-quarters" --equal-budget --fusion-windows-from "$archive/main-full-gsm8k"
python "$observer" prepare "$studies/checkpoint-window-sweep-quarters" --equal-budget --fusion-windows-from "$archive/cross-checkpoint-full-gsm8k"

sbatch "$launcher" "$studies/prompt-window-sweep-quarters"
sbatch --gres=gpu:2 "$launcher" "$studies/checkpoint-window-sweep-quarters"
```

The launcher defaults to `long`, QoS `gpu-12`, and one job per window
in each array. Array indices 0–3 select the four windows in the order above.
For a manifest prepared with a different step count, include index 4
(standalone A) and index 5 (full fusion). Submit prompt fusion with
`sbatch --array=0-5 "$launcher" "$study"`. For checkpoint fusion, use
`sbatch --array=0-3,5 --gres=gpu:2 "$launcher" "$study"` and
`sbatch --array=4 "$launcher" "$study"` so standalone A uses one GPU.
To inspect an evaluation command, run
`bash "$launcher" "$studies/prompt-window-sweep-quarters" --dry-run 0`.
