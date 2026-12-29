# When should a second diffusion model change an answer?

## Material Passport

Experiment-agent · plan v1 · 2026-12-17 · Exploratory analysis of saved deterministic runs. The policy was developed on these test outputs. Prospective performance, runtime and local interventions remain unverified.

**Recommendation.** Keep LLaDA-1.5 as the default. Give the other checkpoint a chance to challenge its solution. Use a change in decoding order to check the challenge. Spend a joint decode only when those three paths have failed to settle the answer. The high-value question for the next study is whether the joint decode beats one more standalone trajectory on exactly those disputes.

The main result is **980/1,319 flexible exact matches (74.30%)**, versus 933 for standalone B and 931 for unconditional averaging. Replacing the last fusion call with standalone B at block size 256 gets **976**. The four-question difference is too small to establish a specific advantage for averaging. I would carry both methods forward. For a tight budget I would stop after the first three paths.

[Per-question audit](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/gsm8k.csv) · [IFEval audit](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/ifeval.csv) · [Prospective decoding, theory and evaluation plan](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/experiment.md)

## What the existing runs tell us

A is LLaDA-8B-Instruct, B is LLaDA-1.5. The suffix gives the block size. All GSM8K paths have a 256-token canvas, 64 steps, four commits per step, five examples, the same prompt, and greedy decoding. F16 is 50/50 arithmetic fusion. L16 is log-probability pooling and J16 is arithmetic fusion with a 0.1 JSD penalty on position priority.

* B16 and A16 solve 771 questions in common. A16 alone solves 138 more, B16 alone solves 162 more, and both fail 248. A selector with access to the labels could reach 1,071/1,319 (81.20%). Adding F16 raises that oracle ceiling to 1,115 (84.53%). Neither ceiling is attainable just by detecting disagreement.
* F16 creates 44 successes on joint failures, yet loses 70 joint successes. In the remaining two groups it gains 76 and loses 52 relative to B16. Together that is 120 fixes and 122 breaks. The new J16 job 490596 also finished, with 928 flexible and 557 strict successes, 117 fixes and 122 breaks relative to B16.
* On 179 of the 242 grade flips between B16 and F16, only the set of positions changed at first divergence. See the [paired study](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/experiment-results-2026-12-16.md). This motivates testing changes in commit order. It does not identify the cause of the final outcome.
* The [earlier weighting methods](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/weighting.py) turn mean entropy or local top-two margins into weights. These can be useful features. A concentrated distribution says little by itself about whether changing the trajectory will repair an error.

## An auditable decision rule

All decisions use **generated text only**. Use the [GSM8K filters](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/lm-evaluation-harness/lm_eval/tasks/gsm8k/gsm8k-cot.yaml) for the explicit “The answer is …” field and the flexible last-number field. Never read exact-match grades, targets or references while choosing. Strip dollar signs and commas, then remove one terminal period. A valid string matches `^-?\d+(\.\d+)?$`. Compare resulting strings exactly. The explicit marker is a task-specific way to save work, not a certificate of correctness.

1. Generate B16. If the explicit and flexible fields agree on a valid number, return B16.
2. Generate A16. If its flexible field is invalid or matches B16, keep B16.
3. Generate A256 from the original prompt. If its flexible field matches A16, return A16. If it matches B16 or is invalid, keep B16.
4. Otherwise generate F16 from the original prompt. Return A16 if F16 repeats A16, or A256 if it repeats A256. Otherwise keep B16. Always return the entire selected response unchanged.

This is a sequential answer selector with a fallback. The same checkpoint is deliberately run with two different sets of eligible positions. The two results can be highly correlated. A recurrence across schedules is evidence whose value must be measured. [Self-consistency](https://arxiv.org/abs/2203.11171) and [first-to-repeat sampling](https://arxiv.org/abs/2612.08857) already motivate answer aggregation and early exit on a repeat. The research opportunity is how to choose the next intervention for these diffusion models and whether it contributes information beyond another standalone pass.

| Last path run | Questions | B16 correct | Selected correct | Changes of response | Fixes / breaks |
|---|---:|---:|---:|---:|---:|
| B16 | 772 | 604 | 604 | 0 | 0 / 0 |
| A16 | 321 | 269 | 269 | 0 | 0 / 0 |
| A256 | 92 | 34 | 66 | 43 | 34 / 2 |
| F16 | 134 | 26 | 41 | 34 | 19 / 4 |
| Total | 1,319 | 933 | 980 | 77 | 53 / 6 |

Only 134 questions (10.16%) reach fusion. Of these, 22 switch to A16 and 12 to A256. Eight of the 53 fixes are on questions both block-16 standalones missed. If F16 proposes a fourth distinct valid answer, accepting it instead of keeping B16 adds nine fixes and seven breaks. I prefer the conservative version because the two extra successes come with seven additional regressions.

**Example of a recovery.** On document 300, the required exercise time is twice the sum of 23 and 16 minutes. B16 outputs 39 and A16 outputs 2. A256 and F16 both give 78. The selected response is A256.

**Example of a failure.** On document 38, 60 miles over 3 + 1.5 + 1.5 hours gives 10 mph. B16 has 10. A16 has 8, A256 has 12 and F16 repeats 8. A shared error overrides the correct answer. A check of the equation would be more useful here than another vote.

## The accuracy and work trade-off

A pass means one model on one canvas. The current [sampler](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/sampler.py) evaluates checkpoints separately. Count 64 for a standalone trajectory, 128 for a joint one. Means below are exact accounting for the indicated policy on archived outputs. They exclude orchestration and assume no caching. The selector has a 320-pass worst case. Approximately one in ten questions takes that longest path.

| Policy | Flexible correct | Strict correct | Fixes / breaks vs B16 | Mean passes |
|---|---:|---:|---:|---:|
| B16 | 933 | 612 | — | 64 |
| A16 | 909 | 528 | 138 / 162 | 64 |
| F16 | 931 | 561 | 120 / 122 | 128 |
| L16 | 931 | 551 | 118 / 120 | 128 |
| J16 | 928 | 557 | 117 / 122 | 128 |
| If B lacks consistent format, take A16 only if it has consistent format | 954 | 732 | 31 / 10 | 90.54 |
| Stop after step 3, default B16 on disputes | 965 | 627 | 34 / 2 | 101.51 |
| Use B256 at step 4 | 976 | 634 | 56 / 13 | 108.01 |
| Use L16 at step 4 | 977 | 634 | 49 / 5 | 114.51 |
| Use J16 at step 4 | 979 | 634 | 52 / 6 | 114.51 |
| **Use F16 at step 4** | **980** | **635** | **53 / 6** | **114.51** |
| Use F16 and accept a new valid fourth answer | 982 | 636 | 62 / 13 | 114.51 |
| Skip the initial format gate, require confirmation as above | 1,018 | 653 | 101 / 16 | 175.75 |

The main policy uses 151,040 model passes in total, 10.54% less work than unconditional F16 and 78.92% more than B16. There is no measured latency improvement. Two devices can be idle at different times in a cascade. The 77.18% ungated result is a higher-compute reference. The largest strict score comes from directly selecting for a benchmark-specific phrase, which illustrates why strict score should be tracked separately.

### Uncertainty and sensitivity

For a paired binary difference with f fixes and b breaks, let d = (f − b)/n. The descriptive 95% interval is d ± 1.96 √(((f + b)/n − d²)/(n − 1)). These pointwise normal intervals omit selection across policies. We explored order, format, pooling, confirmation, and acceptance of novel answers on the same data.

| Comparison of conservative policy against | Fixes / breaks | Difference | Descriptive 95% interval |
|---|---:|---:|---:|
| B16 | 53 / 6 | +3.56 pp | +2.44 to +4.69 |
| F16 | 128 / 79 | +3.71 pp | +1.59 to +5.84 |
| Same policy with B256 last | 20 / 16 | +0.30 pp | −0.59 to +1.20 |

* **Formatting.** On the 368 questions where neither standalone at block 16 produced a strict field, the selector had 25 fixes and 5 breaks. If equivalent decimals are collapsed for routing, accepting an optional trailing decimal point and comparing numeric values, the original flexible metric gives 977 with 47 fixes and 3 breaks. In a separate sensitivity check, keeping the original route and scoring numeric equality instead gives 1,018 vs 974 for B16. This last number uses a different metric.
* **Order.** Using B256 as the third path and F16 as the fourth gives 979. The data do not strongly favor which checkpoint should run at 256. This is a schedule perturbation, which simultaneously changes locality, confidence competition and downstream context.
* **Why a weaker model can help.** A256 alone gets 720. Substituting it blindly whenever B16 lacks the format signal gives 876. Requiring it to corroborate a challenger raises that to 965. On the 226 disputes where A256 is requested it gets 90 correct versus 60 for B16. Selection changes the population.
* **Costs.** Mean and tail work differ. The pass counts are projections under deterministic replay. A claim about speed needs actual elapsed time under matched hardware.

## Transfer beyond GSM8K

For IFEval I tried a separate, small check of the same principle. Look for visible constraints in the prompt and inspect B’s response. Only if a check fails, obtain a challenger. Switch only if it clears all detected checks. The policy reads raw prompt and response text. The saved instruction IDs, keyword arguments and evaluation labels have no role in selection.

The checks cover comma bans, quotation marks, double angle brackets, letter case, the six-asterisk separator, JSON parsing, and explicit numeric word, bullet, placeholder and highlight counts. These are simple string heuristics, so missed and spurious constraints are possible. Among 541 prompts, 260 had a detected check and 107 triggered a challenge.

| Challenger | Changed responses | Strict prompts | Strict instructions | Fixes / breaks vs B | Mean passes |
|---|---:|---:|---:|---:|---:|
| B alone | 0 | 247 | 466 | — | 320 |
| A | 10 | 252 | 474 | 5 / 0 | 383.29 |
| Arithmetic fusion | 9 | 253 | 473 | 6 / 0 | 446.58 |

This exploratory check has few switches and uses a different rule. It gives no general safety assurance. For HumanEval, use only signature, syntax and public examples as possible evidence. Hidden tests must remain sealed until scoring. The archived 45 versus 43 passes for fusion and B warrant no conclusion about a new selector.

## Audit trail

* [Block 16 logs](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/gsm8k-block16/gsm8k) for A, B, F, L and J use jobs 490524, 490525, 490526, 490645 and 490596. [Full-canvas A](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k/prompt_a) and [full-canvas B and fusion](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-full-gsm8k) supply the alternate paths and initial agreement diagnostic. I checked 1,319 matching document and prompt hashes per GSM8K arm, with two filter records each. CSV fields ending in flex and strict are normalized answer **strings**. Import them as text to preserve decimal precision. Fields ending in ok are grades for evaluation only. The control uses B256 last. Ungated skips only the first early exit.
* [IFEval runs](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/ifeval) use 491020, 491021 and the disjoint 491022 shards. Only run directories were included. In the IFEval ledger Y means a detected check passed, N means it failed and blank means none detected. The a, b and f fields refer to A, B and arithmetic fusion. “Chosen” uses A as challenger and “alternative” uses fusion.
* These are joins of saved, complete paths. No new checkpoint inference or GPU timing was performed. The old samples cannot answer what an unobserved shared canvas would have produced.
