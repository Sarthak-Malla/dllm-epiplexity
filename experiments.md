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

**Status.** The plan is prepared and the CPU checks passed. No GPU replay result was saved when this note was written.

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
