# Fusion experiment results · 16 December 2026

Shortening the GSM8K block from 256 to 16 tokens improved flexible exact match for both standalone checkpoints and their arithmetic fusion. At block size 16, both fusion rules finished two questions behind standalone B. Arithmetic fusion finished two questions ahead of B on HumanEval and 21 prompts behind B on IFEval.

## Completion status

| Experiment | Completed | Remaining results |
|---|---|---|
| GSM8K, block size 16 | Shared A, checkpoint B, checkpoint arithmetic fusion, and checkpoint log-probability fusion | Prompt B, prompt arithmetic fusion, prompt log-probability fusion, and both JSD-penalty arms |
| IFEval | A, B, and both full-fusion shards | Full comparison complete |
| HumanEval | A, B, and full fusion | Full comparison complete |
| Earlier GSM8K studies | Both full-canvas ensembles, early-only and late-only schedules, both quarter sweeps, and question 264 replay | The broader replay batch and selective position and token policies remain planned |

Completion reflects successful exits and saved results. Slurm controller access was blocked during this check, so queue status for the five GSM8K arms without results is unknown.

## GSM8K · two checkpoints

Each arm uses the same 1,319 questions and a 256-token canvas with 64 denoising steps. The block-size-16 runs fill one 16-token block at a time, committing four tokens per step.

| Arm | Block size 256 · flexible | Block size 16 · flexible | Block size 16 · strict |
|---|---:|---:|---:|
| Standalone A | 720 (54.59%) | 909 (68.92%) | 528 (40.03%) |
| Standalone B | 705 (53.45%) | 933 (70.74%) | 612 (46.40%) |
| Arithmetic fusion | 736 (55.80%) | 931 (70.58%) | 561 (42.53%) |
| Log-probability fusion | — | 931 (70.58%) | 551 (41.77%) |

The flexible gains from block size 16 were **+14.33 percentage points for A**, **+17.29 for B**, and **+14.78 for arithmetic fusion**. Strict exact match increased by **+1.21**, **+6.97**, and **+2.35** points respectively. The larger flexible gains make the answer-extraction metric important when reporting the effect of block size.

| Paired block-size-16 comparison · flexible | Fixes | Breaks | Accuracy change | 95% CI |
|---|---:|---:|---:|---:|
| Arithmetic fusion vs. A | 154 | 132 | +1.67 pp | −0.83 to +4.17 pp |
| Arithmetic fusion vs. B | 120 | 122 | −0.15 pp | −2.43 to +2.12 pp |
| Log-probability fusion vs. B | 118 | 120 | −0.15 pp | −2.43 to +2.12 pp |
| Log-probability fusion vs. arithmetic fusion | 25 | 25 | 0.00 pp | −1.06 to +1.06 pp |

Arithmetic fusion solved 44 questions both standalones missed and failed 70 questions both solved. Log-probability pooling solved 43 questions both standalones missed and also failed 70 questions both solved. It matched arithmetic fusion on flexible accuracy and scored 10 fewer correct on strict exact match. B was the strongest block-size-16 arm under both scoring rules.

A jobs `490524` and `491747`, B jobs `490525` and `491748`, and arithmetic fusion jobs `490526` and `491746` returned identical responses and grades within each pair. The table uses one result per arm. Log-probability fusion completed as job `490645`. [GSM8K block-size-16 artifacts](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/gsm8k-block16) · [Full-canvas checkpoint results](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-full-gsm8k)

## IFEval · two checkpoints

| Arm | Jobs | Strict prompt accuracy | Strict instruction accuracy |
|---|---|---:|---:|
| Standalone A | `491020` | 209/541 (38.63%) | 417/834 (50.00%) |
| Standalone B | `491021` | 247/541 (45.66%) | 466/834 (55.88%) |
| Arithmetic fusion | `491022-0`, `491022-1` | 226/541 (41.77%) | 436/834 (52.28%) |

Fusion fixed 37 of A’s misses and broke 20 of its successes, for **+3.14 pp** on strict prompt accuracy (paired 95% CI +0.37 to +5.91 pp). Against B, fusion fixed 26 and broke 47, for **−3.88 pp** (−7.02 to −0.92 pp). Fusion passed 12 prompts both models failed and failed eight both models passed.

The two fusion shards covered 271 and 270 distinct prompts. I pooled the per-prompt records and counted individual instruction outcomes across the union to obtain instruction accuracy. All 541 prompts have 320-step trajectories for each arm. [IFEval artifacts](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/ifeval)

## HumanEval · two checkpoints

| Arm | Job | Pass@1 |
|---|---|---:|
| Standalone A | `490455` | 40/164 (24.39%) |
| Standalone B | `490456` | 43/164 (26.22%) |
| Arithmetic fusion | `490457` | 45/164 (27.44%) |

Fusion fixed 12 of B’s misses and broke 10 of its successes, for **+1.22 pp** (paired 95% CI −4.27 to +6.71 pp). Seven problems passed only under fusion and two passed under both standalones but failed under fusion. The interval is wide enough to include both a decline and an improvement. [HumanEval artifacts](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/humaneval)

## Earlier GSM8K results

Counts below are flexible exact match out of 1,319. Shared standalone A scored 720 in both full-canvas comparisons.

| Ensemble | Standalone B | Full fusion | Early only | Late only | Four equal-budget windows |
|---|---:|---:|---:|---:|---|
| Two prompts | 681 | 724 | 715 | 727 | 720, 722, 718, 722 |
| Two checkpoints | 705 | 736 | 719 | 734 | 723, 715, 726, 731 |

In the two-prompt full-canvas ablation, position-only fusion scored 722 and token-value-only fusion scored 715. Early disagreement yielded AUC 0.59 for two prompts and 0.45 for two checkpoints when ranking fixes above breaks. The replay of question 264 showed that a single first-step position-token swap could turn a correct $400 answer into $375. These results motivated the current block-size and slot-selection experiments. [Full-canvas prompt results](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k) · [Full-canvas ablations](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k-ablations) · [Earlier research brief](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/gsm8k-fusion-research-brief.pdf)

## Verification and interpretation

I matched per-example scores by document hash within each comparison and checked that saved samples matched their trajectory records. Confidence intervals are pointwise percentile intervals from 100,000 paired bootstrap draws over questions or prompts. The report uses the strongest observed standalone within each current benchmark as the main reference. Across these runs, fusion sometimes recovers problems that both models miss. HumanEval shows a small, uncertain net gain over B, GSM8K block size 16 is close on flexible accuracy and lower on strict accuracy, and IFEval favors B.

## Plots and trajectory analysis

The figure packet contains accuracy, paired fixes and breaks, fix/break trajectories, and the GSM8K block-size comparison. [Four-page plot packet](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/fusion-results-plots.pdf)

| Comparison | Median first changed commit step, fixes / breaks | First divergence changes only positions, fixes / breaks | First divergence changes only tokens, fixes / breaks |
|---|---:|---:|---:|
| GSM8K block 16, arithmetic vs. B | 5 / 5 | 88/120 · 91/122 | 31/120 · 29/122 |
| GSM8K block 16, log-probability vs. arithmetic | 17 / 23 | 8/25 · 8/25 | 17/25 · 16/25 |
| HumanEval, arithmetic vs. B | 6.5 / 5.5 | 12/12 · 10/10 | 0/12 · 0/10 |
| IFEval, arithmetic vs. B | 1 / 1 | 26/26 · 46/47 | 0/26 · 1/47 |

**Ordinary fusion mainly changes positions at the first divergence.** It did so on 179 of the 242 GSM8K questions whose grades changed and on all 22 HumanEval questions whose grades changed. On IFEval, the first changed commit involved only end-of-text or end-of-turn token IDs in 24 of 26 fixes and 40 of 47 breaks. This identifies a common early difference. It does not establish that the end-token placement caused the final grade change.

**Log-probability pooling more often changes the token first.** Compared with arithmetic fusion at block size 16, 33 of the 50 grade changes first differed only in token values at the same positions. This gives a concrete behavioral difference despite equal final flexible accuracy. The medians of steps 17 and 23 are conditional on 25 examples per outcome and should be read descriptively.

The trajectory figure compares commit sets at the same step number. I ignore order within a step because the sampler writes all four tokens together. A position change means the sets differ. A token change means at least one shared position receives a different token. The lower panels plot the share of newly committed candidate positions absent from the baseline's same-step set, averaged within ten progress bins. Once trajectories diverge, this measures how their commits differ on independently evolved canvases. [Trajectory figure](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/03-fix-break-trajectories.png)

The generator, figure data, and individual PNGs sit alongside the packet. [Analysis artifacts](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis)
