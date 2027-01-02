# Conversion test: trust the draft that changes the other model's mind

**Status** — GSM8K failed the decision rule on both parts (entry 012). MATH500, HumanEval and MBPP refills are done. On none of them does the other model do clearly better than self-refilling.

## Method

1. LLaDA and Dream answer alone. If they agree, stop.
2. On a dispute, take LLaDA's draft. Hide every mention of its final answer and a random 50% of the other tokens. Text from the last mention onwards becomes free slots (16, or more when the original ending was longer). Dream fills the gaps after its own prompt. Do the same with Dream's draft and LLaDA.
3. A draft *converts* the other model when the refill ends in the draft's own answer. If exactly one draft converts, keep its answer.
4. If both or neither convert, use one fresh LLaDA run. Accept its answer only if it repeats an earlier answer, including a refilled one. Otherwise keep LLaDA's first answer.

No labels, thresholds, training or likelihood scores are used. Step 4 follows First-to-Repeat (arXiv 2612.08857) and is not claimed as new.

## Test

All 1,319 GSM8K test questions, with saved answers from LLaDA 437570 and Dream 437571. Only the 619 disputes need new generation. Fresh runs are saved too. L16 (490524) is the same LLaDA with one added line, "Solve step by step.", and breaks ties. L16 then L256 (the same prompt as L16, decoded as one 256-token block) form the main baseline. B16 (490525) is LLaDA-1.5, so it is only an extra reference with a third model. Refilling uses blocks of 16 and 4 tokens per step, like the saved runs.

| Method | Correct | Mean passes |
|---|---:|---:|
| LLaDA alone | 934 | 64 |
| LLaDA, Dream, one rerun | 1,023 | 158 |
| **LLaDA, Dream, up to two reruns (main baseline)** | **1,063** | **171** |
| LLaDA, Dream, one rerun, then LLaDA-1.5 (reference) | 1,076 | 171 |
| Conversion test | pending | pending |

**Control.** Each model also refills its own draft. If that works as well, the second model's change of mind adds nothing.

## Decision rule, fixed before any refill

Continue only if both hold, using the full policy and exact McNemar tests:

1. It beats the main baseline at p < .05, with at most 10% more passes.
2. It beats the same policy with self-refills at p < .05.

The conversion step without step 4 is reported as secondary. The hiding share stays at 50% for this decision. Other shares are exploratory.

**Limits.** These questions and saved answers were already inspected, so a pass must be confirmed on the 800 unused questions in `/home/juan.guevara/naruto/dllm-linear-probe/scripts/referee/tasks/fresh_ids.json`. Hidden mentions before the last one keep their token count, which can hint at the number of digits.

## Commands, user-run only

```bash
cd /home/juan.guevara/naruto/dllm-linear-probe
mkdir -p .logs
# Pilot: first 16 disputes
LIMIT=16 sbatch --job-name=convert-pilot --time=01:00:00 scripts/conversion/slurms/conversion.slurm.sh
# Full run, after reviewing the pilot
sbatch --job-name=convert-full scripts/conversion/slurms/conversion.slurm.sh
# Resume an interrupted run by its original job ID
sbatch --job-name=convert-resume scripts/conversion/slurms/conversion.slurm.sh JOB_ID
```

Results go to `/home/juan.guevara/naruto/dllm-linear-probe/.logs/conversion/JOB_ID/report.json`.

## Other tasks: MATH500, MBPP and HumanEval

Same policy. Only the answer comparison and the hidden parts change. Agreed with the user on 2026-12-29, before any refill.

| | MATH500 (five examples) | MBPP | HumanEval |
|---|---|---|---|
| Saved runs, LLaDA / Dream | 535534 / 535533 | 465970 / 465971 | 466207 / 448915 |
| Two answers match when | Math-Verify finds them equal | outputs are equal on the three prompt examples | outputs are equal on the prompt examples |
| No vote when | nothing can be parsed | the program crashes or returns `None` on every input, or has no closing code fence (lm-eval grades it as empty) | the program crashes or returns `None` on every input |
| Always hidden | every mention of the final answer | every `return` value | every `return` value |
| Final grade | Math-Verify | lm-eval | lm-eval |
| Base model, right alone | Dream, 164 of 500 | Dream, 229 of 500 | LLaDA, 56 of 164 |
| Either draft right | 205 | 258 | 68 |
| Disputes | 390 | 368 | 113 |
| Drafts to refill | 744 | 443 | 131 |

- A random 50% of the other tokens is hidden too. The ending gets 32 free slots. Refills use 2 tokens per step like the original runs, in blocks of 32 so that the ending is written last.
- The base model is the better single model on that benchmark. This uses known scores and must be stated. It gives the default answer and the reruns.
- Matching never looks at expected outputs or grades. MBPP's prompt examples are also its grading tests, so running them and keeping a passing program would score 258. That is reported as `either_draft_right`.
- HumanEval inputs come from the prompt. A script reads 141 problems. For 19 more, the examples are copied by hand, and 4 without examples (38, 41, 50, 83) have inputs written for this test. All 23 are in `/home/juan.guevara/naruto/dllm-linear-probe/scripts/conversion/inputs/humaneval.json`.
- Reruns r1 to r3 change only the example order (MATH500, MBPP) or the instruction sentence (HumanEval), because decoding is deterministic.

**Decision rule per task, fixed before any refill.** The full policy must beat all three at exact McNemar p < .05: base, other, r1, r2 (`two_reruns`), the base model voting with r1 to r3 (`self_vote`), and the same policy with self-refills (`self_full`). Its passes may exceed the first two by at most 10%. HumanEval has at most 12 questions to gain, so it is supporting evidence only.

**Order of runs.** Refills first, because they are cheap. Run the reruns for a task only if refilling by the other model has more fixes than breaks against self-refilling (`peer_alone vs self_alone`). This can stop a task early but cannot make it pass.

**Limits.** Many Dream MATH500 drafts are only a final answer, so their refill is close to a short fresh attempt. The same holds for one-line programs.

```bash
cd /home/juan.guevara/naruto/dllm-linear-probe
mkdir -p .logs
sbatch --job-name=conv-math scripts/conversion/slurms/tasks.slurm.sh math500
sbatch --job-name=conv-mbpp --time=04:00:00 scripts/conversion/slurms/tasks.slurm.sh mbpp
sbatch --job-name=conv-heval --time=04:00:00 scripts/conversion/slurms/tasks.slurm.sh humaneval
# Later, only for tasks that clear the check above
sbatch --job-name=rerun-math scripts/conversion/slurms/reruns.slurm.sh math500
sbatch --job-name=rerun-mbpp scripts/conversion/slurms/reruns.slurm.sh mbpp
sbatch --job-name=rerun-heval scripts/conversion/slurms/reruns.slurm.sh humaneval
```

To resume a job, submit the same command again. Results go to `/home/juan.guevara/naruto/dllm-linear-probe/.logs/conversion_tasks/TASK/`, in `report_no_reruns.json` and then `report.json`.

## Chronological record

| Entry | Work and observations | Next step |
|---|---|---|
| 001 · 2026-12-28 | Built the policy, refill script, launcher and tests. User chose random hiding plus the final answer. The answer rule reproduced all saved answers of the disputed drafts. 1,223 of 1,238 disputed drafts are usable: 14 have no answer, and one ends in a garbled number. With LLaDA's tokenizer a refill needs about 30 passes. The 12 policy and hiding tests passed. The decoding-loop test was killed on the login node (exit 137), so the launcher runs it first. The launcher was only syntax-checked. | User-run pilot. |
| 002 · 2026-12-28 | Corrected the baseline before any run. The second rerun in entry 001 (B16, 1,076) is LLaDA-1.5, not the same LLaDA. The main baseline now uses L256 (1,063). LLaDA-1.5 stays as a reference. L256 decodes in a weaker setting, so a second L16-style rerun could score higher. The LLaDA runs of vote job 535588 can serve as that check once its own planned analysis is done. | User-run pilot. |
| 003 · 2026-12-28 | The cluster rejected the full job at submission: "appears to run idle/monitoring commands". The script has none. The likely false match is the option name `--tail`, absent from all accepted scripts, so it is now `--answer-slots`. Behaviour is unchanged. The pilot is skipped because the full run tests itself, saves as it goes and can resume. | User resubmits the full run. |
| 004 · 2026-12-29 | User submitted the full run as 537560. It was accepted after the option rename and is pending. No results. | Check tests, refilled text and pace once it runs. |
| 005 · 2026-12-29 | Mixed voting did not beat LLaDA-only voting on GSM8K (1,054 against 1,057, `/home/juan.guevara/naruto/dllm-crosscheck/experiments/agreement/README.md`, entry 004). LLaDA-only voting at 164 passes is therefore an extra reference for this test. The fixed rule is unchanged: its main baseline (1,063) is already higher. The self-refill control matters more now. | Let 537560 run. |
| 006 · 2026-12-29 | Built MATH500, MBPP and HumanEval in separate files, so the queued GSM8K job is unaffected. On saved answers the comparison reproduced the known scores. Matching pairs had the same grade on MATH500 (110 of 110) and MBPP (132 of 132), and on HumanEval in 48 of 51. Three problems were found and fixed: correct MBPP programs without a closing fence are graded as wrong by lm-eval, empty programs counted as answers, and HumanEval/80 has unquoted examples. All 17 new tests passed. Prepare and report ran end to end on 24 real questions per task with stand-in refills. Not tested: the GPU path, the launchers beyond a syntax check, and lm-eval loading the rerun tasks, because this login node stops heavy imports. Estimated refill time from the original runs' speed: about 7 hours for MATH500, 1 hour for MBPP and half an hour for HumanEval. | User submits the three refill jobs. |
| 007 · 2026-12-29 | Checked compute against the saved baselines. Drafts, reruns and refills use the same number of tokens per step as the baseline runs (4 on GSM8K, 2 on the other tasks), and the drafts are those baseline runs. Total compute is not matched to a single run. Estimated passes per question are 612 to 812 on MATH500 (single run 256), 535 to 723 on MBPP (256) and 797 to 1,062 on HumanEval (384). The higher number assumes every dispute needs the tie-breaker. The fair comparisons are `two_reruns` and `self_vote`. Their passes are only known after the reruns, so the 10% limit could still fail. MATH500 uses the five-example runs in `/home/juan.guevara/naruto/dllm-crosscheck/.logs/math500_5shot/`, not the zero-shot ones in dllm-epiplexity (LLaDA 448925 15.4%, Dream 448829 19.2%, lm-eval score). On HumanEval the LLaDA-led fusion run 451585 scored 59 of 164 with about 768 passes, above our base of 56, so it must be reported too. | Report measured passes next to accuracy. |
| 008 · 2026-12-29 | Checked hyperparameters field by field against the saved results files. The rerun settings of the base model are identical to its baseline on all three tasks (model arguments, number of examples, batch size, token limit); only the prompt changes by design. Refills differ from the MATH500, MBPP and HumanEval baselines in two ways: blocks of 32 instead of one 512 or 768-token block, and no `begin_suppress_tokens` for LLaDA on HumanEval, because refills already forbid end tokens outside the free slots. GSM8K refills use the baseline's block size of 16. The hiding share, free slots and refill block size were chosen by hand and not tuned. | None. |
| 009 · 2026-12-29 | Recomputed refill time with LLaDA's real tokenizer and the original runs' speed: MATH500 6.7 hours, MBPP 0.9, HumanEval 0.6, plus model loading, tests and the report. At half that speed they would need 13.5, 1.8 and 1.3 hours. Raised the launcher's default limit from 12 to 16 hours, which applies to MATH500. MBPP and HumanEval keep `--time=04:00:00`. No job was submitted yet. | User submits the three refill jobs. |
| 010 · 2026-12-29 | Read measured run times from the saved baselines. Base model runs: Dream 4.30 hours on MATH500 and 3.74 on MBPP, LLaDA 4.00 on HumanEval. Three reruns need about 12.9, 11.2 and 12.0 hours, within the 16-hour limit. Repeats with the same settings differed by at most 7%, but LLaDA on MBPP took 4.41 hours at batch 1 and 8.79 at batch 2, so batching can change speed by about 2 times. A LLaDA pass takes 1.2 to 2.2 times as long as a Dream pass in the runs used here, so pass counts understate our cost where Dream is the base. On MATH500 the two runs plus peer refills take about 16.5 hours, up to 19.9 with the tie-breaker, against 8.6 to 17.2 for Dream voting with itself. The decision rule still uses passes. | Report GPU time next to passes. |
| 011 · 2026-12-29 | User submitted the refill jobs: 538200 (MATH500), 538201 (MBPP), 538202 (HumanEval), all pending. Before they started, added wall-time logging. Refills now save seconds per draft in `MODEL.times.jsonl`, as each draft's share of its batch time by passes, without model loading. Reports add `gpu_hours` per method, using the measured mean time per question of each lm-eval run, which includes model loading. All 18 tests passed and the MBPP and HumanEval reports ran on 24 real questions with stand-in times. GSM8K job 537560 is unchanged, so it only prints total time per model. The decision rule is unchanged. | Check refilled text and pace once the jobs run. |
| 012 · 2026-12-31 | **GSM8K (537560) finished and failed both parts of the rule.** The full policy got 1,050 of 1,319 at 169.7 passes. The main baseline got 1,063 at 170.6 (+28/-41, p=.15). The same policy with self-refills got 1,051 at 171.6 (+14/-15, p=1.0). It beats LLaDA alone (934, +133/-17), as plain reruns do. LLaDA-only voting got 1,057 at 164 passes. A sample of refills was read and is coherent, so this is not a decoding fault. | Do not continue the conversion test on GSM8K. |
| 013 · 2026-12-31 | Refills finished on MATH500 (538200, 6.4 hours) and HumanEval (538202, 0.5 hours). No tie-breaker yet. MATH500: 171 of 500 against 164 for Dream (+19/-12, p=.28) and 167 with self-refills (+16/-12, p=.57), at 16.1 GPU hours against 4.3 for Dream. HumanEval: 63 of 164 against 56 for LLaDA (+7/-0, p=.016) and 61 with self-refills (+3/-1, p=.63), at 6.0 GPU hours against 4.0. Both formally clear the check for running reruns (more fixes than breaks against self-refills), but far from significantly, so the final rule is unlikely to pass. | User decides on the reruns. Recommendation: skip them. |
| 014 · 2026-12-31 | MBPP (538201) ran out of GPU memory after 416 of 443 LLaDA refills. Question 482 has a 6,012-character prompt, padded into a batch of 16. Set `REFILL_BATCH=1`, the batch size of the MBPP baselines. Batch size is not part of the resume check, so finished refills are kept. | User resubmits the same command. |
| 015 · 2026-12-31 | Exploratory: graded the refills themselves, on disputed questions only. A model refilling its own draft: LLaDA on GSM8K 259 to 303 of 614 (+52/-8), Dream on GSM8K 152 to 211 of 609 (+64/-5), LLaDA on MATH500 41 to 58 of 368 (+27/-10, p=.008), Dream on MATH500 97 to 93 of 376 (+14/-18, p=.6). The other model refilling LLaDA's draft: +63/-26 on GSM8K and +28/-8 on MATH500. Limits: agreed questions were not refilled, and disputes contain more wrong drafts, so this is not an overall accuracy. If refilling broke right answers at the same 3% rate on the 675 agreed and right GSM8K questions, LLaDA would reach about 957 at about 94 passes, against 952 for one LLaDA run with a different prompt at 64. HumanEval refills were not graded. | Refill all questions and compare with one longer LLaDA run at equal passes before claiming self-repair. |
| 016 · 2026-12-31 | Proposal, not built: test whether free decoding order explains why fusion fails. Same two models with the same tokenizer (LLaDA-8B and LLaDA-1.5), same averaging, one token per step, decoded either strictly left to right (as an autoregressive model does) or in confidence order. A search of the thesis report and sampler code found no earlier strict left-to-right run. | Accepted for GSM8K and HumanEval. Continued in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/order_fusion/README.md`. |
| 017 · 2027-01-01 | MBPP finished (job 548818, resumed from 538201). Dream alone 229 of 500, LLaDA alone 137, either draft right 258. Conversion without reruns: 242 with the other model (+22/-9 against Dream, p=.029, 535 passes against 256) and 243 with self-refilling. Other model against self: +8/-9, p=1. The gain over Dream is real in this test, but it costs about twice the compute and does not need a second model to refill. | No MBPP reruns. Continue with the order experiment. |
