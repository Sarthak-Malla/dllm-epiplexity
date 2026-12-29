# Referee ensemble: let fusion settle disputes instead of writing answers

**Status** — The rule works on saved answers for all four tasks, with more fixes than breaks. That evidence is exploratory. A test on 800 unused questions is prepared and not submitted.

## Why averaging tokens fixes and breaks equally

A fused decode is a new solution. It is about as likely to be wrong as either model, so it loses questions the models had right while gaining others. On GSM8K, LLaDA-led fusion broke 144 of the 675 questions both models had right. When LLaDA and Dream give the same answer they are right on 675 of 700, so there is little to gain there and much to lose.

## Method

1. LLaDA and Dream each answer the question alone.
2. If the answers match, keep the answer. Fusion never runs.
3. If they differ, run fusion as a referee. If it repeats Dream's answer, use Dream's response. If it repeats LLaDA's answer, or gives a third answer, keep LLaDA's response.

A base answer is lost only when two other runs make the same mistake. The rule has no thresholds, labels or training. More referees can follow, stopping at the first repeated answer. The code is `settle()` in `/home/juan.guevara/naruto/dllm-linear-probe/scripts/referee/referee.py`.

**Comparing answers.** GSM8K compares numbers. MATH500 uses Math-Verify equivalence. Code compares the outputs of both programs on inputs shown in the prompt. Expected outputs were not used. Text without a comparable answer is not covered.

## Evidence on saved answers

Fixes/breaks are against the base, the stronger single model on that task. p is exact McNemar, unadjusted. No new generation was run.

| Task (base) | Fusion | Fusion writes every answer | Fusion writes disputed answers | Fusion as referee |
|---|---|---:|---:|---:|
| GSM8K (LLaDA, 934 of 1,319) | LLaDA-led | 867, +176/-243 | 1,006, +171/-99 | **1,019, +96/-11**, p=4e-18 |
| | Dream-led | 887, +167/-214 | 1,000, +159/-93 | **1,021, +96/-9**, p=2e-19 |
| MATH500 (Dream, 114 of 500) | LLaDA-led | 162, +87/-39 | 164, +81/-31 | 143, **+43/-14**, p=2e-4 |
| | Dream-led | 128, +71/-57 | 137, +66/-43 | 128, **+20/-6**, p=.009 |
| MBPP (Dream, 229 of 500) | Dream-led | 187, +39/-81 | 205, +37/-61 | **236, +13/-6**, p=.17 |
| | LLaDA-led | 141, +33/-121 | 190, +32/-71 | **235, +11/-5**, p=.21 |
| HumanEval (LLaDA, 56 of 164) | LLaDA-led | 59, +18/-15 | 64, +17/-9 | 62, **+9/-3**, p=.15 |
| | Dream-led | 52, +16/-20 | 56, +15/-15 | **59, +7/-4**, p=.55 |

More runs help on GSM8K. Adding a second LLaDA run (490524) gives 1,073 (+156/-17), and Dream-led fusion after that gives 1,098 (+183/-19).

### What this does not show

- **A second model may not be needed.** LLaDA-only voting reached 1,007 (+77/-4). A plain LLaDA rerun was as good a referee as fusion, 1,023 against 1,019. Fusion as such has no demonstrated advantage.
- **MATH500.** Writing answers with LLaDA-led fusion beat refereeing, 162 against 143. The Dream baseline is weak because it rarely reasoned without examples. With five examples Dream alone gets 164.
- **Code gains are small** and not statistically clear.
- **Selection.** The rule was chosen after seeing these questions, and the base was chosen by its score.
- **Cost.** GSM8K needs about 188 model passes per question, against 64 for LLaDA alone and 128 for fusion everywhere.
- **Ceiling.** The referee gave a third answer on 320 of 619 GSM8K disputes. LLaDA was right on 88 of those and Dream on 44.

### Tried and dropped

- **Corrupted tokens as an error signal.** Saved answers contain visible decoding damage, such as "morningakes" with log probability -9.8. Counting such tokens picked the right answer poorly on GSM8K disputes (AUC at most .62).
- **Likelihood as a tie-break.** Mean log probability clipped at -1, summed over both models, had AUC .64 GSM8K, .72 MATH500, .87 MBPP and .64 HumanEval. Its best GSM8K threshold added 1 question there and none on MBPP or HumanEval. A looser threshold helps MBPP, but that would be tuning on the test.

## Related work

- [TIE](https://arxiv.org/abs/2606.16281) ensembles LLaDA and Dream by passing the more reliable partial answer to both models. It reports GSM8K 78.77 and 78.39 rising to 83.47. The parts of the paper we read contain no agreement check and no fixes/breaks count. It is the baseline to beat.
- [First-to-Repeat](https://arxiv.org/abs/2612.08857) stops when an answer appears twice. Our stopping rule is the same. [ModelSwitch](https://arxiv.org/abs/2504.00762) uses consistency to switch between models. Both were read as abstracts only.
- [MBR-Exec](https://arxiv.org/abs/2204.11454) already selects programs by matching execution results.
- [A 2026 audit](https://arxiv.org/abs/2607.08065) finds agreement a positive but weak predictor of correctness, worst for the most self-consistent model.

The voting rule is therefore not new. The possible contribution is showing that fusion of diffusion models hurts as an author and helps as a referee, if the test below holds.

## Test on unused questions

800 GSM8K training questions, sampled with seed 20261228 after excluding 1,088 used in earlier saved runs. The IDs are frozen in `/home/juan.guevara/naruto/dllm-linear-probe/scripts/referee/tasks/fresh_ids.json`. Decoding matches 437570, 437571 and 446637. Training questions may have been seen during model training, which affects all arms.

| Ensemble | Runs |
|---|---|
| Referee (main) | LLaDA, Dream, then fusion on disputes |
| Rerun as referee | LLaDA, Dream, then LLaDA with another prompt |
| LLaDA only (control) | LLaDA with three prompts |

**Decision rule, fixed on 2026-12-28 before any run**

1. *More fixes than breaks:* the referee ensemble beats LLaDA alone at McNemar p < .05 and has at least three fixes per break.
2. *A second model matters:* the referee ensemble beats LLaDA-only voting at p < .05. If only rule 1 holds, credit voting and not the ensemble.

Fusion against the rerun as referee is reported as secondary.

```bash
cd /home/juan.guevara/naruto/dllm-linear-probe
mkdir -p .logs
# Pilot on 16 questions
LIMIT=16 sbatch --job-name=ref-pilot --time=01:00:00 scripts/referee/slurms/referee.slurm.sh authors
# Full run, one GPU, then fusion on disputes, two GPUs
sbatch scripts/referee/slurms/referee.slurm.sh authors
sbatch --job-name=ref-fusion --gres=gpu:2 --mem=128G --time=06:00:00 --dependency=afterok:AUTHORS_JOB scripts/referee/slurms/referee.slurm.sh fusion AUTHORS_JOB
```

From earlier runtimes the authors job should take about 5 hours and fusion about 1.6. The fusion job writes report.json and referee_answers.jsonl to `/home/juan.guevara/naruto/dllm-linear-probe/.logs/referee/AUTHORS_JOB/`. Generation imports the pipeline from `/home/juan.guevara/naruto/dllm-crosscheck`, so avoid editing dllm there while these jobs run.

## Reproduce the table

```bash
python /home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/replay.py
```

The scripts that built answers.json are kept in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/build/` as a record. Saved programs ran with no network, `/home` hidden, and CPU, memory and file-write limits.

## Chronological record

| Entry | Work and observations | Next step |
|---|---|---|
| 001 · 2026-12-28 | Tested token damage and likelihood as correctness signals on saved scores from 531938. Both too weak to use. | Test agreement on every task. |
| 002 · 2026-12-28 | Replayed fusion as author, on disputes only, and as referee. The referee had more fixes than breaks in all eight comparisons, four of them at p < .05. Prompts 2 to 4 of running jobs 535588 and 535589 were not opened. | Confirm on unused questions. |
| 003 · 2026-12-28 | Added the rule, launcher, frozen questions and tests. Ten CPU tests passed. The three prompt tests were killed on the login node while loading lm-eval, so the launcher runs them before generation. The launcher itself has only had a syntax check. | User-run pilot. |
| 004 · 2026-12-28 | User submitted pilot 537193 (authors stage). At 20:21 it was pending on priority, with an estimated start of 05:52 on 2026-12-29. No results yet. | Check prompt tests, routing and timings when it finishes. |
| 005 · 2026-12-28 | Read wandb project dllm-ensemble (read-only). All runs below are GSM8K, 1,319 questions, zero examples, 256 tokens, block 16, one token per step, flexible-extract. **Dream alone 82.56%** (g96obahi, repeated by ulx8ujhx). LLaDA alone 78.24% (c7jdn52s), 78.17% with begin suppression (zmrsmwo9). TIE with token change count 79.08% (470435) and 78.99% (476719). Projection fusion with the same decoding got 76.5% LLaDA-led (486451) and 75.6% Dream-led (486188). So every fusion method tried scores below Dream alone. The TIE prompt differs from the baselines, and it uses LLaDA-8B-Instruct, not LLaDA-1.5. wandb holds totals only. The baseline commands did not log samples, and the TIE per-question files are in a home folder this account cannot read. | The prepared test uses 64 steps and LLaDA as base, which is far below Dream here. Do not run the full test until it is redesigned around these baselines. |
| 006 · 2026-12-28 | The user pointed out that fewer steps with good accuracy is a win, so compared accuracy per model pass. Entry 005 mixed two scorers. Under the harness metric used by wandb, the 64-step runs score LLaDA 67.7%, Dream 62.7%, referee 74.1 to 74.4% at 188 passes, and LLaDA, Dream, LLaDA rerun, then both fusions 80.0% at 198.5 passes (about 114 sequential rounds with models in parallel). References: LLaDA 78.24% and Dream 82.56% at 256 passes, TIE about 79% at 506 passes. The cascade was picked after seeing these answers, and the 64-step runs use five examples while the 256-step runs use none. Script: `/home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/cost.py`. | Keep the fast setting. Run Dream alone at 64 and 128 steps with zero examples, since that is the baseline at equal or lower cost. |
| 007 · 2026-12-28 | Searched `/home/juan.guevara/naruto/dllm-epiplexity/.logs` for baselines. Full GSM8K test runs of one model exist only at 64 steps with five examples (437570, 437571). No zero-example 64-step run was found, and no full-test 128-step run. Job 431372 has zero-example, 128-step (two tokens per step) answers on 768 GSM8K training questions: LLaDA 581, Dream 562, Dream with a second sample picked by confidence 558, fusion of commit positions 551 (final number against gold). The referee rule on the same saved answers gives 642 (83.6%, +74/-13) from LLaDA and 639 (83.2%, +79/-2) from Dream, at 348 mean passes. Saved correctness flags give 636 and 635. Three smaller pilots (32, 32 and 64 questions) went from no change to +6. Script: `/home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/fresh_128.py`. Limits: training questions, a different prompt and fusion variant from the 64-step runs, analysed after the fact, and no same-model voting control. | Needed on the same questions: each model alone at 256 steps, and same-model voting at equal passes. |
| 008 · 2026-12-28 | Clarified how code answers were compared in the offline replay. The inputs are chosen by our script (`experiments/referee/analysis/build/code_dump.py`), not by lm-eval. MBPP uses the calls in `test_list`: all three are shown in the prompt for all 500 questions, but they are also the calls lm-eval grades on. HumanEval uses only docstring examples, while grading uses hidden tests. Expected outputs were never read. | On MBPP, matching programs therefore get nearly the same grade by construction. Report this, and use separate generated inputs in any new code experiment. |
| 009 · 2026-12-28 | Proposed policy, untested: **conversion test**. On a dispute, hide every second 16-token block and every appearance of the final answer in one model's draft, and let the other model refill it. Do this in both directions. If only one draft makes the other model abandon its own answer for the draft's answer, take that answer. Otherwise keep the default. It uses the refilled answer and no likelihood, because likelihood judging failed in crosscheck run 531938 and jobs 426502 and 426545. Nearest work read in part: BMC (arXiv 2604.16565) masks and reconstructs with the same model and scores similarity. dVoting (2602.12153) remasks inconsistent tokens of one model and votes. Reasoning Relay (2512.20647, search summary only) continues another model's prefix. Offline bounds on GSM8K at 64 steps, numeric match: LLaDA 934, LLaDA rerun as third vote 1023, perfect choice between the two answers 1086 of 1319. | Test on the 411 GSM8K questions where exactly one model is right, against a plain rerun at equal passes and same-model refilling. Confirm on the frozen 800 questions. |
| 010 · 2026-12-28 | Design decision for the conversion test, untested: always run both refills, since stopping after the first would favour whichever draft is tested first. If exactly one draft converts the other model, take its answer. Otherwise add one fresh LLaDA run and accept its answer only if it repeats an earlier answer, else keep the default. First-to-Repeat (arXiv 2612.08857) is cited as the stopping rule, not claimed as new. Because a fresh run can confirm a third answer, the test must cover all 619 GSM8K disputes, not only the 411 where exactly one model is right. The tie-break rerun is already saved (L16). | Compare with plain reruns at equal mean passes, and report the conversion step alone. |
| 011 · 2026-12-28 | The conversion test from entries 009 and 010 is built in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/conversion/README.md`, with random hiding instead of alternate blocks. The fair baseline is harder than entry 009 implied: LLaDA, Dream and up to two reruns get 1,076 of 1,319 at 171 mean passes. | Follow the conversion README. |
| 012 · 2026-12-28 | Correction: B16 in entries 006 and 011 and in `cost.py` is LLaDA-1.5, a third model, not a LLaDA-8B rerun. With reruns of LLaDA-8B only, the chain gets 1,063, not 1,076. L16 is LLaDA-8B with "Solve step by step." added to the prompt. | None. |
| 013 · 2026-12-29 | The pre-planned voting test (jobs 535588, 535589) found no gain from mixing Dream into LLaDA voting: 1,054 against 1,057 of 1,319. This answers this experiment's main open question at this decoding setting. | Pilot 537193 and the 800-question run are no longer needed in their current form. |
