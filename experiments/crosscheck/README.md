# Can LLaDA and Dream jointly tell a right answer from a wrong one?

**Status** — The full run (531938) failed the gate on all four tasks, so the repair stage is not justified in its planned form.

## Goal

Build an ensemble in which both models decide which spans of a shared draft stay, reopen or get replaced. That requires a joint score that tracks correctness. Stage 1 tests only that score, on saved answers. It is a go/no-go check, not an ensemble result.

## Stage 1 method

1. Take the saved LLaDA, Dream and two fused answers for each question. HumanEval uses LLaDA with early-stop suppression (466207), its fair baseline.
2. Split an answer's tokens into short spans of 4 and shuffle them into up to 8 groups. Hide one group at a time and record each model's log probability of the hidden tokens.
3. Repeat with the question removed. The main score is the mean per-token difference, called `contrast`. The score with the question alone is `raw`.
4. Standardize each model's scores within a task without labels. Compare the two standalone answers on questions where exactly one is right.

| Arm | Meaning |
|---|---|
| llada, dream | One model judges both answers |
| self | Each model judges only its own answer |
| cross | Each model judges only the other's answer |
| both | Sum of the two judges, equal to self + cross |
| length | Longer answer wins |

## Decision rule, fixed before any real score

Continue to repair only if, on at least two tasks, `contrast/both` picks the right answer more often than always trusting the stronger model, and its AUC beats both single judges and answer length. Settings live in `/home/juan.guevara/naruto/dllm-crosscheck/scripts/crosscheck/conf/crosscheck.conf` and are shared by all tasks. These benchmarks were already inspected, so a pass needs confirmation on fresh questions.

| Task | Questions | LLaDA right | Dream right | Exactly one right | Always trust the stronger |
|---|---:|---:|---:|---:|---:|
| GSM8K (numeric match) | 1,319 | 934 | 827 | 411 | 63.0% |
| MATH500 (Math-Verify) | 500 | 99 | 114 | 145 | 55.2% |
| MBPP | 500 | 137 | 229 | 150 | 80.7% |
| HumanEval | 164 | 56 | 44 | 36 | 66.7% |

HumanEval has too few disagreements to be decisive. The fused answers are scored for later use and do not affect the decision.

## Commands, user-run only

```bash
cd /home/juan.guevara/naruto/dllm-crosscheck
mkdir -p .logs
# Pilot: first 8 questions of each task
LIMIT=8 sbatch --job-name=xcheck-pilot --time=01:00:00 scripts/crosscheck/slurms/crosscheck.slurm.sh
# Full run, after reviewing the pilot
sbatch --job-name=xcheck-full scripts/crosscheck/slurms/crosscheck.slurm.sh
# Resume an interrupted run by its original job ID
sbatch --job-name=xcheck-resume scripts/crosscheck/slurms/crosscheck.slurm.sh JOB_ID
```

Results go to `/home/juan.guevara/naruto/dllm-crosscheck/.logs/crosscheck/JOB_ID/report.json`. Time limits are guesses until the pilot gives timings. The pilot checks execution only, since it is too small to judge the signal.

## Chronological record

| Entry | Work and observations | Next step |
|---|---|---|
| 001 · 2026-12-27 | Created the worktree from b986c2a. Added candidate collection, masked scoring, analysis, launcher and CPU tests. Collected counts match earlier results. LLaDA's tokenizer reproduced all 951 sampled answers exactly. Dream's tokenizer check was killed on the login node (exit 137), so the job performs it before scoring. | User-run pilot. |
| 002 · 2026-12-27 | A dry run with random scores failed the gate, as it should. Answer length alone reached AUC .73 on MATH500 and .64 on MBPP, so beating length was added to the decision rule before any real score. | User-run pilot. |
| 003 · 2026-12-27 | Pilot 529993 (8 questions per task, A100 40 GB) finished in about 3 minutes. Both models scored all 32 questions, every answer round-tripped through both tokenizers, and no score was missing except the one empty answer. LLaDA took 111 s and Dream 73 s including loading, which scales to at most about 4 hours for the full set. Only 6 questions had exactly one right answer, so accuracy says nothing. | Inspect score sanity. |
| 004 · 2026-12-27 | Dream gave its end marker a mean log probability near -31 on its own answers. The scorer used the chat marker, but Dream's config sets `<|endoftext|>` as end and padding token. Corrected the marker and added it to the saved settings so old and new scores cannot mix. Pilot 529993 Dream scores are invalid. The decision rule is unchanged. | Second pilot. Dream's end score should rise sharply. |
| 005 · 2026-12-28 | Full run 531938 scored all 2,483 questions in 196 minutes, with 0 round-trip failures. Dream's end marker now averages -0.01 to -0.09 on its own answers, so the fix worked. **Gate: no task passed.** `contrast/both` AUC was .477 GSM8K, .433 MATH500, .404 MBPP and .479 HumanEval. Subtracting the no-question score removed the signal. | See 006. |
| 006 · 2026-12-28 | Exploratory, unadjusted p values. `raw` scores carry some signal, but a second judge adds nothing clear. Two-way choice, raw/both vs stronger model: GSM8K 909 vs 934 (p=.08), MATH500 111 vs 114 (p=.86), MBPP 239 vs 229 (p=.09), HumanEval 52 vs 56 (p=.56). On MBPP Dream judging alone got 240 (+18/-7, p=.043), and both vs Dream alone was +3/-4. The two judges' margins correlate .86, .62, .64 and .77 in the same task order. | Do not build repair on these scores. |
| 007 · 2026-12-28 | Dream's saved MATH500 answers (448829) are under 40 characters on 444 of 500 questions, median 2, although the prompt asks for reasoning. LLaDA's median is 1,226. The MATH500 fusion gain over Dream (162 vs 114) therefore compares worked solutions with bare answers. Fusion still beat LLaDA where LLaDA wrote at least 300 characters, 122 vs 91 of 435 (+59/-28, p=.0012, post hoc). | Get a Dream MATH500 baseline that reasons before claiming a gain. |
| 008 · 2026-12-28 | Prepared the 5-example MATH500 comparison, not yet submitted. Dream, LLaDA and LLaDA-led fusion get the same five worked examples (four standard Minerva examples with formatting repaired, one written here). Decoding matches 448829, 448925 and 452344. Blocking a first end token was dropped because only 18 of 500 Dream answers were empty. The login node killed the lm-eval tests (exit 137), so the launcher runs them before generation. **Reading, fixed in advance:** compare with paired McNemar tests on Math-Verify scores. Fusion helps only if it beats the better single model at p < .05. If most Dream answers are still under 40 characters, stop before running fusion. | User submits Dream and LLaDA. |
| 009 · 2026-12-28 | MATH500 jobs 535533 (Dream) and 535534 (LLaDA) are queued. Post hoc, unadjusted analysis of saved GSM8K answers, script `/home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/analysis/gsm8k_agreement.py`. Fusion broke 144 (LLaDA-led) and 121 (Dream-led) of 675 questions both models had right. When LLaDA 437570 and Dream 437571 agree (700 questions) they are right 96.4%. LLaDA agreeing with a second LLaDA run (490524) is right 93.2% of 842. Majority vote, ties to LLaDA (934 alone): LLaDA+Dream+Dream-led fusion 1,021 (+96/-9). LLaDA+LLaDA+Dream 1,023. LLaDA only, three setups, 1,007, not clearly different from 1,023 (+48/-32, p=.09). Four runs, stopping at the first repeat: LLaDA, Dream, LLaDA, fusion 1,073 against LLaDA only 1,014 (+94/-35, p=2e-7). That control is weak, since two of its four runs score only 744 and 712. A LLaDA-1.5 mix (437570, 490524, 490525) reached 1,045. MATH500 vote of all four with ties to fusion got 171 vs 162 (p=.049), but the tie rule was chosen after seeing results. | Compare with a LLaDA-only vote built from equally strong runs. |
| 010 · 2026-12-28 | MATH500 jobs 535533 (Dream) and 535534 (LLaDA) started at 13:21 and passed their prompt tests. Dream had 14 of 125 batches logged at about 118 s each. LLaDA had no progress lines yet. Slurm writes the progress bar in 1,024-byte chunks, about 14 batches at a time, so this silence is expected early on. | Check that LLaDA progress appears. |
| 011 · 2026-12-28 | Dream MATH500 with five examples, 535533, finished in 4 h 18 min. Math-Verify 0.9.0 gives **164 of 500**, against 114 without examples (+79/-29, p=1.6e-6). The built-in stricter scorer gives 152. Rescoring the old runs reproduced 114, 99 and 162. Dream alone now matches zero-shot LLaDA-led fusion (164 vs 162, +58/-56, p=.93), though the prompts differ. Answers under 40 characters fell from 444 to 137, median length rose from 2 to about 100. The short answers score 14/137 and the longer ones 150/363. The stop condition in 008 (most answers still short) is not met, so the fusion run is allowed. | Wait for LLaDA 535534, then compare with five-example fusion. |
| 012 · 2026-12-29 | LLaDA MATH500 with five examples, 535534, finished in 9 h 39 min. Math-Verify 0.9.0 gives **108 of 500**, against 99 without examples. The strict scorer gives 105. The same script reproduced Dream's 164. Dream beats LLaDA +97/-41 (p=2e-6), so Dream's 164 is the bar for any five-example fusion run. The models give equivalent answers on 110 questions, 67 of them right, and at least one is right on 205. LLaDA's median answer is 1,238 characters, with 48 under 40. Both runs decode 512 tokens as one block. On GSM8K one-block decoding was much weaker for LLaDA (744 against 952 with the same prompt), so it may hold LLaDA back here too. | Hold the fusion run until the GSM8K voting and conversion results are in. |
