# Does free writing order explain why averaging two diffusion models fails?

**Status** — no results yet. The first five GPU jobs failed within a minute on a faulty node (entry 005) and must be submitted again. Older saved runs point against the idea (see Evidence so far).

## Line of thinking

1. Averaging LLaDA with a second model fixes some answers and breaks about as many. We want to know why, because averaging is a common way to combine autoregressive (AR) models.
2. An AR model always writes the next place. Averaging can only change **which token** goes there.
3. A masked diffusion model also chooses **where** to write next, by confidence. Averaging changes that choice too.
4. So averaging has a second way to go wrong in diffusion models. It can start a solution that neither model would have started, even when both agree on every token.
5. If that is the main cause, taking the choice of place away should remove most of the damage. Writing strictly left to right does exactly that, with the same models, the same averaging and the same number of steps.

### What can be proved

**Left to right, agreement is safe.** Both models see the same text and predict the same place. If token t is the first choice of both, then t has the highest probability in each, so it also has the highest average. Averaging must write t.

**In free order, agreement is not safe.** Suppose both models want the same token at every blank and differ only in confidence:

| Confidence | Blank 1 | Blank 2 | Blank 3 | Writes first |
|---|---:|---:|---:|---|
| Model A | 0.9 | 0.1 | 0.6 | blank 1 |
| Model B | 0.1 | 0.9 | 0.6 | blank 2 |
| Average | 0.5 | 0.5 | 0.6 | blank 3 |

The average writes where neither model would. This shows that the path can change. It does **not** show that the change lowers accuracy. Only the experiment can show that.

### What we must not claim

- That averaging works for AR models. [When to Ensemble](https://arxiv.org/abs/2510.15346) reports that averaging at every token can hurt long answers there too.
- That left-to-right LLaDA is an AR model. It still sees the blanks after the current place and was trained on random masks. The test isolates writing order, not the whole difference between the two families.
- That nobody has studied this. One web search found no work on averaging masked diffusion models under different orders. That is not a full review.

## Evidence so far

All of it is on GSM8K, with four tokens per step.

| Evidence | Points |
|---|---|
| Averaging only the place gives +79/−77 against LLaDA alone, and only the token gives +6/−11 (two prompts of one model, block 256) | for |
| The first difference from the single model was a change of place in 227 of 232 breaks, but also in 230 of 231 fixes | for, but place changes help as often as they hurt |
| LLaDA with LLaDA-1.5, on 475 questions that both models get right at block 256 and at block 16: fusion loses 11 at block 256 and 30 at block 16 (9 lost only at 256, 28 only at 16, p = .003) | **against**: less freedom of order came with more damage |

The last row is new (`/home/juan.guevara/naruto/dllm-linear-probe/experiments/order_fusion/analysis/saved_blocks.py`). It does not settle the question. Block 16 is not strict left to right, and with four tokens per step several tokens are written without seeing each other. Still, it makes a rejection more likely than we first thought.

## Experiment

| | Strict left to right (block 1) | Free order (block = answer length) |
|---|---|---|
| LLaDA-8B-Instruct alone (`a`) | run | run |
| LLaDA-1.5 alone (`b`) | run | run |
| Equal average of the two (`fusion`) | run | run |

- **Models.** Both share one tokenizer and chat template (compared file by file), so no translation between vocabularies is involved.
- **Tasks.** GSM8K: the first 660 of 1,319 test questions, five examples, 256 tokens. The other 659 stay unused by this experiment for confirmation. HumanEval: all 164 problems, no examples, 512 tokens. The two tasks show whether the effect holds for both math and code.
- **Decoding.** Greedy, one token per step in every run, batch 16. Only the block size differs between the two orders.
- **GPUs.** Two per job. The single models run side by side, one per GPU. Fusion then puts one model on each GPU.
- **End markers.** HumanEval keeps the rule from run 466207 that lowers the confidence of end markers, now in all arms. Left to right it has no effect, because only one place is open.
- **Early finish.** A batch stops once every answer has an end marker in a finished block. Tests confirm that the text stays the same.
- **Records.** Each fused answer stores its writing order, and how often averaging chose a place or a token that neither model would have chosen.

### Decision rule, fixed on 2026-12-31 before any run

Take the questions that both single models answer correctly under **both** orders. Count the ones fusion loses in only one of the two orders and compare the counts with an exact McNemar test.

| Verdict | Condition on GSM8K |
|---|---|
| Supported | Fewer losses left to right, p < .05, **and** a better balance of fixes and breaks against the better single model |
| Rejected | At least as many losses left to right |
| Unclear | Anything else |

GSM8K decides. HumanEval has too few shared right answers to decide alone, so it only shows whether the direction repeats.

### What each result means

- **Supported.** Free order is a main cause of the damage. Next: run `fusion-place` and `fusion-token` in free order to split the effect, then confirm on the 659 unused questions.
- **Rejected.** Fusion also fails when the place is fixed, so the choice of place is not the main cause. The likely remaining cause is that two different correct solutions get mixed word by word, which can also happen in AR models. The paper must then drop the claim that diffusion is special here.
- **Unclear.** Run `block32` for a middle point and use the unused questions.

## Commands, user-run only

Run from `/home/juan.guevara/naruto/dllm-linear-probe`. Start with the pilot. It runs all three arms on 16 questions, which checks memory, the two-GPU setup and the speed.

```bash
pilot=$(LIMIT=16 sbatch --parsable --job-name=order-pilot --time=01:00:00 scripts/order_fusion/slurms/order.slurm.sh gsm8k free)
```

Then the experiment. `afterok` holds these jobs until the pilot succeeds:

```bash
sbatch --dependency=afterok:$pilot --job-name=order-gsm-left scripts/order_fusion/slurms/order.slurm.sh gsm8k left
sbatch --dependency=afterok:$pilot --job-name=order-gsm-free scripts/order_fusion/slurms/order.slurm.sh gsm8k free
sbatch --dependency=afterok:$pilot --job-name=order-he-left scripts/order_fusion/slurms/order.slurm.sh humaneval left
sbatch --dependency=afterok:$pilot --job-name=order-he-free scripts/order_fusion/slurms/order.slurm.sh humaneval free
```

Submitting the same command again resumes from the last finished batch. Results go to `/home/juan.guevara/naruto/dllm-linear-probe/.logs/order_fusion/TASK/report.json`.

Never let two jobs with the same task and order run at once, because both would write to the same files.

**Time.** Earlier runs took 0.11 s (GSM8K, batch 16) and 0.23 s (HumanEval, batch 4) per question and model pass. With the single models side by side, free order should take about 15 hours for GSM8K. For HumanEval it should take 8 to 16 hours. Left to right should be shorter because of the early finish. The limit is 24 hours per job. The pilot will check this.

## Log

| Entry | What happened | Next |
|---|---|---|
| 001 · 2026-12-31 | The user asked to test the idea on GSM8K and HumanEval and to document the reasoning. Built the sampler, evaluation, report, launcher and 18 tests, which all pass on the CPU. With the same settings the sampler writes the same tokens as the original one. | Pilot |
| 002 · 2026-12-31 | Checked the saved block-256 and block-16 runs before any GPU time. They point against the idea. The first version of the rule compared different questions under the two orders, so it was replaced, before any run, by the rule above. | Pilot |
| 003 · 2026-12-31 | The user queued the four jobs and a pilot with one GPU each (548906 to 548909 and 548925), then asked for two GPUs. The launcher now uses two GPUs, runs the single models side by side, and uses batch 16 instead of 8. Dry runs with stubbed commands gave the right device for each arm, and fusion did not start after a failed single run. The one-GPU jobs were still pending and must be cancelled before the new ones are submitted. | User cancels and resubmits |
| 004 · 2026-12-31 | The user cancelled the one-GPU jobs and submitted two-GPU ones: pilot 548932, GSM8K left 548933 and free 548934, HumanEval left 548935 and free 548936. All pending. Checked HumanEval at batch 16 from the real prompts: the longest is 868 tokens, so the longest canvas is 1,380. Estimated peak is about 28 GiB of 40 on the busier GPU (weights 14.9, all logits 5.2, kept logits up to 5.7, about 2 for the rest). Not measured yet. The pilot covers only GSM8K, which needs less. | Check the pilot, then the first HumanEval batches |
| 005 · 2027-01-01 | Jobs 548932 to 548936 all ran on gpu-32 on 31 December and failed before loading a model. There, nvidia-smi showed ERR! for GPU 0, 18 GB was already in use on GPU 1, and PyTorch could not use the GPUs. The 18 tests passed in each job. Nothing was generated. The launcher now excludes gpu-32 and checks that both GPUs work and have 34 GiB free. The long jobs now wait for the pilot to succeed. | User resubmits |
