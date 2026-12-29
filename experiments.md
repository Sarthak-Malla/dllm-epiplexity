# Experiment lineup

The next comparisons ask whether fusion helps under more ordered decoding, whether changing the fusion rule improves on arithmetic averaging, and whether the gains transfer beyond GSM8K.

| Experiment | Runs | Matched comparison | Status and dependency |
|---|---:|---|---|
| GSM8K, 16-token blocks, arithmetic fusion | 5 | Shared A, standalone B, and full fusion for each of the two ensembles. Compare with the completed 256-token-block runs. | Launcher and CPU checks passed. This supplies the controls for both new GSM8K fusion policies. |
| GSM8K, 16-token blocks, JSD slot penalty | 2 | One run per ensemble at `jsd_lambda=0.1` versus its 16-token-block arithmetic fusion control at zero penalty. | Ready to run. Use slot-change frequency and paired fixes and breaks to guide any later tuning. |
| GSM8K, 16-token blocks, log-probability pooling | 2 | One run per ensemble at `log_prob=True` and zero JSD penalty versus its 16-token-block arithmetic fusion control. | Ready to run. Compare both policy variants against the shared arithmetic control. |
| HumanEval, two checkpoints | 3 | Standalone A, standalone B, and arithmetic full fusion. Use 512 new tokens, 128 steps, and a 512-token block. Score pass@1. | Launcher and trajectory logging verified with dry runs and CPU tests. |
| IFEval, two checkpoints | 1 smoke + 3 evaluation runs | Run the two-GPU full-fusion smoke test on the longest tokenized prompt, then evaluate A, B, and arithmetic full fusion. Use 1,280 new tokens, 320 steps, and a 1,280-token block. Score prompt-level strict accuracy. | JSONL smoke job 490940 completed on the longest prompt with all 320 steps. |

This lineup totals nine full GSM8K runs, six full cross-task runs, and one IFEval smoke test. HumanEval jobs 490455–490457 completed with 40, 43, and 45 correct out of 164 for A, B, and full fusion. IFEval smoke job 490408 stopped during dataset loading. Its replacement, job 490940, completed generation and scoring. Slurm submission status for jobs without local artifacts is unverified.

Both IFEval entry points read Google's `ifeval_input_data.jsonl` at revision `966cd89545d6b6acfd7638bc708b98261ca58e84` from the worktree's Git-ignored `.data/ifeval/<revision>/` directory. The loader downloads the pinned file there if absent. The local task `ifeval_jsonl` uses the original harness scorer and preserves row order for longest-prompt selection. [Pinned Google IFEval file](https://huggingface.co/datasets/google/IFEval/blob/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl)

## Submit the full IFEval comparison

Submit A and B as single jobs. Submit full fusion as a two-task array because the longest-prompt smoke test took about 96 seconds to generate, which extrapolates to roughly 14.4 hours for 541 prompts. The array partitions the official rows into 271 even-indexed and 270 odd-indexed examples. For the final fusion result, pool both shards' per-example scores. Compute instruction-level accuracy over all individual instruction outcomes.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
mkdir -p /home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/cross_task_slurm.sh

sbatch --partition=long --qos=gpu-12 --job-name=ifeval-a --gres=gpu:1 "$launcher" run ifeval a
sbatch --partition=long --qos=gpu-12 --job-name=ifeval-b --gres=gpu:1 "$launcher" run ifeval b
sbatch --partition=long --qos=gpu-12 --job-name=ifeval-fusion --gres=gpu:2 --array=0-1 "$launcher" run ifeval fusion
```

The completed full-canvas GSM8K runs and early-only, late-only, and quarter sweeps provide the historical comparisons. The question 264 replay is also complete. It reproduced the change from the correct $400 to $375 after a single first-step commit swap, with A handling the rest of decoding. [Replay result](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-commit-replay-264/job-490261/summary.json)

The broader shared-canvas replay batch and the separate position and token policies below remain planned follow-ups.

# Check if early-only fusion shows indication of correctness
> we have queue the jobs 486198 - 486201
I’d keep the existing 10% canvas-fill boundary and add the two missing schedules:

| Schedule | First 10% of canvas fill | Remaining decoding |
|---|---|---|
| Standalone A | A | A |
| Early-only fusion | Fuse | A |
| Late-only fusion | A | Fuse |
| Full fusion | Fuse | Fuse |

Early-only versus standalone A measures the effect of turning on fusion just for the early window, including how those early commits affect the rest of the answer. Full fusion versus early-only measures what continuing to fuse adds after the same fused prefix. The late-only arm tells us whether fusion can help after starting from A’s prefix.

For the disagreement question, I’d log both views on the same A-only prefix before using disagreement to decide whether to fuse. That gives us a signal available at decision time. The early-only comparison answers a separate question about whether spending second-view passes early improves final accuracy.

# Test position and token policies for dLLM ensembling

**Research question.** Can a second dLLM improve task accuracy by changing a specific decoding decision at a matched inference budget?

The two-prompt and two-checkpoint GSM8K runs showed small overall gains from fusion. JSD was unreliable for separating fixes from breaks. In the completed runs with comparable commit logs, the first observable divergence changed only the selected positions in 227 of 232 breaks and 230 of 231 fixes. Commit order is therefore the first mechanism to isolate.

## 1. Replay the first changed commit

Start with the prepared GSM8K question 264 replay. A scored $400 and early prompt fusion scored $375. The replay checks A's original first commit, then swaps A's end marker at position 249 for fusion's ` is` token at position 248. The other three commits stay the same. Both branches use A for all remaining steps. The settings are 64 decoding steps, 256 new tokens, and a 256-token block.

**Status.** The GPU replay completed. The control matched the archived $400 response, and the one-swap branch reproduced the $375 error. [Replay result](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-commit-replay-264/job-490261/summary.json)

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
sbatch /home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/gsm8k_commit_replay_slurm.sh
```

After checking question 264, extend the replay to a diagnostic batch of fixes, breaks, and unchanged questions. Branch from the same A-only canvas immediately before the first divergent commit. Use the same number of commits in each branch and continue with A after that step.

| Branch | Positions | Token values at those positions |
|---|---|---|
| Control | A | A |
| Position intervention | Fused | A |
| Token intervention | A | Fused |
| Combined intervention | Fused | Fused |

Save the shared prefix, applied commits, and final grades. This batch is for investigating the mechanism. Evaluate the resulting policy on fresh questions.

[Replay plan and job outputs](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-commit-replay-264) · [Trajectory audit](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/trajectory-error-audit/audit-summary.json)

## 2. Compare two selective fusion policies

### Policy A — Conservative position changes

Start with A's selected positions and use A's token values throughout. Let B move a position into the commit set only when it is close to A's selection cutoff and B ranks it highly. Replace the lowest-ranked eligible incumbent from A to preserve the commit count. Test whether limiting position swaps preserves fixes while reducing breaks. Choose the near-cutoff margin and B rank threshold on development questions.

### Policy B — Selective token changes

Keep A's selected positions. Use A's proposed token by default. On those positions, allow the second view to change the token only when A's top two candidates are close and B strongly prefers the proposed alternative. Test whether B contributes useful token values while preserving A's commit order. Choose both margins on development questions.

## 3. Evaluate at matched cost

Freeze both policies before evaluating on held-out questions. Compare paired task accuracy, fixes, breaks, total forward passes per question, and runtime. Use the stronger standalone run and an equal-budget fixed-window rule as baselines. Include full fusion as a higher-cost reference. Count every B call used to make a decision, including calls that leave A's commit unchanged. Report paired uncertainty intervals and validate on a fresh benchmark or model pair before claiming generalization.

# GSM8K fusion with 16-token blocks

**Research question.** Does full probability fusion improve GSM8K accuracy when the decoder commits tokens left to right in 16-token blocks? The full-canvas experiments let widely separated positions compete for the same commits. Restricting that competition to one block at a time tests whether the fusion gain persists under a more ordered decoding schedule.

## Settings

- Run the same 1,319 GSM8K test questions with the original five-shot chat prompts and seed 0. Use flexible exact match as the primary metric and strict exact match as a secondary metric.
- Keep 256 new tokens and 64 decoding steps. With a block size of 16, the decoder completes 16 blocks from left to right. Within each block, it greedily commits four tokens per step over four steps. The model sees the full canvas, including masked positions in future blocks. Only unfilled positions in the current block are eligible for commitment.
- Use BF16, batch size 1, and softmax temperature 1.0 for both views. Full fusion averages the two probability distributions with equal weight at every step. The average determines both which positions to commit and which tokens to write. The decoder excludes the mask token and uses the original GSM8K end-token handling.

## Run matrix

Prompt A adds “Solve step by step.” Prompt B adds “Write the equations and check each calculation.” Both comparisons use the same block-size-16 standalone A.

| Run | Checkpoint and prompt | GPUs | Archived correct at block size 256 |
|---|---|---:|---:|
| Shared standalone A | LLaDA-8B-Instruct, prompt A | 1 | 720 |
| Standalone B, two checkpoints | LLaDA-1.5, prompt A | 1 | 705 |
| Full fusion, two checkpoints | LLaDA-8B-Instruct and LLaDA-1.5, both with prompt A | 2 | 736 |
| Standalone B, two prompts | LLaDA-8B-Instruct, prompt B | 1 | 681 |
| Full fusion, two prompts | LLaDA-8B-Instruct with prompts A and B | 1 | 724 |

## Submission

Use the CSCC partition and QoS with the seven-hour limit from the previous CSCC GSM8K jobs.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
mkdir -p /home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/cross_task_slurm.sh
cscc_flags=(--partition=cscc-gpu-p --qos=cscc-gpu-qos --time=07:00:00)

sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-a --gres=gpu:1 "$launcher" run gsm8k a
sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-checkpoint-b --gres=gpu:1 "$launcher" run gsm8k b
sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-checkpoint-fusion --gres=gpu:2 "$launcher" run gsm8k fusion
sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-prompt-b --gres=gpu:1 "$launcher" run gsm8k-prompts b
sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-prompt-fusion --gres=gpu:1 "$launcher" run gsm8k-prompts fusion
```

Each job writes benchmark results, scored samples, and `trajectories.jsonl` with per-step commit positions and token IDs. [Block-size-16 results directory](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/gsm8k-block16)

## Analysis

1. Match questions by document hash. For each ensemble at each block size, report accuracy for A, B, and fusion. For fusion versus each standalone, report paired fixes, breaks, net gain, and a paired 95% confidence interval.
2. Compare the gain from fusion at block size 16 with its gain at block size 256, using the same standalone arm as the reference in both settings. This accounts for changes in standalone accuracy when the block size changes. At block size 256, fusion gained 4 correct answers over A for two prompts and 16 for two checkpoints.
3. Count questions where fusion succeeds and both standalone runs fail, and questions where fusion fails and both standalone runs succeed. For fixes and breaks, inspect the first block and step where the trace diverges from A. Note whether the first change affected the positions, the token values at shared positions, or both.

**Status.** All five launch commands passed dry runs. CPU tests verified that both standalone and fused decoding commit four tokens per step inside the active block for all 64 steps. No completed block-size-16 results were present in the worktree when this section was written.

## Disagreement penalty for slot selection

Test whether prioritizing agreement within a block improves accuracy by allowing the two views to commit positions they agree on earlier. Rank each eligible mask by the highest fused token probability minus `jsd_lambda` times the exact Jensen–Shannon divergence between the two views at that position, in nats. Write the fused argmax token at each selected position.

Start with `jsd_lambda=0.1` for both ensemble configurations and compare each with its existing block-size-16 full-fusion control at `jsd_lambda=0`. The schedule selects the four highest-scoring eligible slots at each step regardless of their scores, so each block still finishes in four steps. Under this rule, disagreement changes the order in which slots fill.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/cross_task_slurm.sh
cscc_flags=(--partition=cscc-gpu-p --qos=cscc-gpu-qos --time=07:00:00)

sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-checkpoint-jsd-0.1 --gres=gpu:2 "$launcher" run gsm8k fusion 0.1
sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-prompt-jsd-0.1 --gres=gpu:1 "$launcher" run gsm8k-prompts fusion 0.1
```

Each job saves `trajectories.jsonl` under its ensemble's `fusion-jsd-0.1` directory, alongside the benchmark scores. Each step logs the committed positions and token IDs, the slots unpenalized fusion would have chosen on that same canvas, mean JSD across eligible slots, and the committed slots' JSD, fused confidence, and final priority scores.

Compare fixes and breaks against unpenalized fusion and standalone A. Plot how often the penalty changes the selected slots by block and decoding step. Use the first changed slot to link the intervention to downstream trajectory changes. If `0.1` barely changes slot selection, test `0.2` on development questions. If it repeatedly defers high-confidence slots and increases breaks, test `0.05`. Treat any setting chosen after inspecting the GSM8K test scores as exploratory and confirm it on fresh questions.

## Log-probability pooling

Test whether normalized geometric pooling improves accuracy over arithmetic probability averaging at block size 16. Keep the same examples, checkpoints, prompts, temperatures, and commit schedule. Use `log_prob=True` and `disagreement_penalty=0.0` for both ensemble configurations.

Apply token suppression before computing each view's log-softmax. Average the two log-probabilities with equal weights and normalize the result with softmax. The maximum of the resulting distribution determines slot priority, and its argmax determines the token. This lets low support from either view affect the fused token probabilities directly.

```bash
cd /home/juan.guevara/naruto/tse-ensemble-building-through-experiements
mkdir -p /home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs
launcher=/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/cross_task_slurm.sh
cscc_flags=(--partition=cscc-gpu-p --qos=cscc-gpu-qos --time=07:00:00)

sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-checkpoint-logprob --gres=gpu:2 "$launcher" run gsm8k fusion log-prob
sbatch "${cscc_flags[@]}" --job-name=gsm8k-b16-prompt-logprob --gres=gpu:1 "$launcher" run gsm8k-prompts fusion log-prob
```

Each run saves its scores and `trajectories.jsonl` in the `fusion-log-prob` directory for its ensemble. The trajectory records include each step's committed positions, token IDs, and normalized confidence at the committed positions. Compare paired accuracy, fixes and breaks, and the first changed commit against arithmetic fusion with zero JSD penalty. The arithmetic fusion runs with a JSD penalty provide a second comparison.
