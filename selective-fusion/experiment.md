# A prospective test of selective fusion in masked diffusion

## Material Passport

Experiment-agent · plan v1 · 2026-12-17 · Unverified proposals and analytical guarantees. [Archived evidence and definitions](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/README.md) are exploratory. This document makes no claim of priority.

## 1. Separate the decisions

A deterministic step maps a canvas to a set of position-token pairs. The models can disagree about **where** to write, **what** to write, or **how much** to write. Their terminal solutions can also differ even after initially identical actions. Use a separate objective for each question.

| Decision | Evidence available before action | Evaluation after rollout |
|---|---|---|
| Call another model | B-only features, remaining budget | Marginal fixes minus breaks per additional pass |
| Change an action | Competing proposals on the same canvas | Paired final task reward from the same starting state |
| Accept a finished solution | Recurrence under different schedules or visible checks | Whole-response task score |
| Accelerate without changing B | Equality of verified states, or an irreversible stop prefix | Exact output equality, latency and throughput |

The archived selector is ready for a prospective comparison. The following local intervention is a higher-risk research proposal. Its aim is to recover cases that no existing complete solution solves.

## 2. Have A challenge the order in which B reasons

**Hypothesis.** A can help by identifying which unknown to resolve first. B can then use its own conditional distribution to fill the remaining positions. Some order changes disappear by the end of a block. Others change a number, operator or entity that later reasoning depends on. Distinguishing these cases before spending a complete trajectory is the central experiment.

### An implementable pilot with one fork

Keep block size 16, four simultaneous commits, 64 steps and the same terminal handling. Freeze prompts and tie handling. Use batch size one for the causal pilot.

1. Run B normally. On the first step of each eligible block compute B's gap between the fourth and fifth largest position confidences. Pick the first block with a gap below a fixed development quantile, subject to a cap of one attempt. Include a uniformly chosen block and a fixed early block as controls. No A information is free at this stage.
2. At that state ask A for its four preferred positions. If the two sets differ, take A’s highest-ranked outsider and remove B’s lowest-ranked incumbent outside A’s set. Keep the other three assignments exactly as B chose. Write **B’s** argmax at the new position. If there is no outsider, keep B. Restrict the first experiment to nonterminal substitutions, and report excluded cases. Separately test terminal-only changes given the IFEval pattern.
3. Keep an untouched B branch. Finish both versions of this block with B. With a fork at the first step this costs one A call and at most three extra B calls before the boundary. The ordinary B branch costs its usual four steps. Update all views from the actual branch state.
4. Compare complete token IDs on the two canvases, including special tokens. If identical, discard the branch. If different, either choose at the boundary or finish both for offline causal labels. A difference alone is insufficient grounds for switching.
5. In the discovery run, finish both with B and compute paired final reward. Never feed a test grade back into generation. Reserve an untouched set to evaluate the entire frozen procedure, including occasions where no branch fires.

**A possible boundary test.** Mask the same nonempty subset H of identical, nonterminal positions in the completed block in each branch. Pick up to four using a fixed hash of prompt ID and position. Leave the differing tokens visible. Measure how well each context reconstructs the same held-out tokens. For model m and branch c define

    S_m(c) = mean over i in H of log p_m(original token i | c with H masked)

Use float32 log-softmax. The difference S_m(challenge) − S_m(base) measures compatibility with common context. Skip this feature if H is empty. It costs two calls per scoring model, even if batched. A simple ablation requires positive differences for both models. This criterion might select fluent wrong arithmetic. Test it against the actual paired reward. Do not score an unmasked token against itself or compare different reconstruction targets. Include a version with no reconstruction calls.

**Why test this particular fork?** In the block-16 logs, initial A and B commits shared on average 3.51 of four exact position-token pairs. All four matched on 765 questions, yet 183 of those pairs of trajectories already differed at the first block boundary. Conversely, 190 of 554 initially different actions ended with the same first block. These counts compare two independent paths, with different models after step one. The proposed paired intervention isolates the single substitution by using B on both continuations.

### Causal controls and cost

From the identical pre-action state, also test a B-only swap using its fifth-ranked position, a random permissible swap, A token on one disputed B position with positions fixed, and a combined swap with A's token. Record availability separately. For a factorial decomposition use the **same** alternative position set in the order and combined arms, and define value substitution on both position sets as A argmax on every selected position. For terminal rewards R, the interaction is R11 − R10 − R01 + R00. Compare common-support cases and entire policies including no-ops. The saved question 264 replay establishes a possible failure mode, not the average effect.

For one fork and both reconstruction models the deployment ceiling is 64 + 1 + 3 + 4 = **72 model passes**, before any early exit. Scoring zero, one or two models gives different budgets. Label collection via paired continuations costs more. Compare against B using the extra budget for a slower schedule, B-only branching, entropy/margin weighting on the same consultation schedule, and the existing full fusion. If a B-only swap performs equally well, prefer that simpler intervention.

## 3. What can actually be guaranteed?

### Agreement and uncertainty

If A and B share an argmax at a position, that token is a maximizer of every convex probability mixture at that position. This follows by weighting the two nonnegative score differences against each competitor. Ties need common handling. Neither the order of positions nor the correctness of the joint assignment follows.

Example with perfect marginals: exactly one of three bits must equal one, uniformly over 100, 010 and 001. Both models predict zero with probability 2/3 at each position. Committing all three agreements yields 000, which has zero joint probability. With k possible locations the top-token confidence approaches one as k grows. Thus even low entropy and large margins cannot certify the whole action. [DEMASK](https://arxiv.org/abs/2604.02560) addresses dependence explicitly under assumptions about conditional influence. Its distributional bound has a different target from task accuracy.

### Benefit of intervention

Let Y0 and Y1 be final binary success on paired base and altered rollouts, D = Y1 − Y0, X information available at the decision, C incremental work and λ a value per pass. The expected net value of switching with indicator g(X) is

    E[g(X) D] = P(switch and fix) − P(switch and break).
    With costs, switch when E[D − λ C | X] > 0.

This follows by conditioning on X and maximizing a linear function over the two choices. If an estimated advantage is uniformly within ε of the true conditional advantage, switching only above ε gives nonnegative expected net value relative to default at that decision. This is a conditional theorem. The uniform error premise has not been established. Already spent consultation costs must be included at the earlier call decision.

For a sequential policy let stop mean returning the best currently eligible answer. The value of another call j is the expected best downstream value after observing j minus its cost and the value of stopping now. Estimate this by backward induction on paired development paths. Fit separate probabilities of a fix and a break or regress their signed difference. Use only features available at each stage. Include explicit-format availability, response structure, gaps, entropy, task checks, common-state disagreements and remaining budget. Compare with the deterministic rule first. A full-fusion grade cannot label an isolated position edit.

### A finite-sample release rule

Use independent, representative, identically distributed prompt pairs and a policy frozen independently of the confirmation sample. For a prespecified comparator, count fixes f and breaks b. Conditional on m = f + b, the number of fixes is binomial with parameter p_fix/(p_fix + p_break) when discordance has positive probability. Under no positive net gain that parameter is at most 1/2. The one-sided exact test is the upper tail of Binomial(m, 1/2) at f, with p-value 1 for m = 0. This is the exact paired sign test. It requires no independence between models. It tests average gain, with no individual guarantee.

To bound damage as well, use the one-sided Clopper–Pearson upper limit on b out of all n prompts. For an allowed damage rate τ, require that upper limit ≤ τ. The metric here is the unconditional probability of breaking a B success. For a rate conditional on B success, change the denominator accordingly. Choose τ before testing. For K candidate policies and both claims, a simple simultaneous procedure uses α/(2K) per test or bound. Count additional comparator claims in the family. Deploy B if none qualify. This follows the calibration logic of [Learn then Test](https://arxiv.org/abs/2110.01052). Changing models, prompts or task distribution requires renewed evaluation. Multiple seeds on one question do not create independent prompts.

## 4. Take the agreement speed idea seriously

**Literal baseline.** Within the current block compute both top tokens on each eligible position. Write every agreement. If masks remain, rerun B on the updated state and fill up to four using normal B priority. Repeat. If no agreement exists reuse the current B logits for that B step. Advance only when the block is complete. Never count a stale standalone prediction made before a nonempty write. Log a separately named full-canvas variant.

In the archived full-canvas checkpoint run, the first pass had median 227 agreements out of 256, mean 224.43 and 10th–90th percentiles about 200–245. That median would freeze 89% of the canvas before conditioning on any new token. Some of these may be end markers. The block-16 traces store selected commits and lack dense per-position votes. They cannot estimate the task score or actual step count of this policy.

**Cost sanity check.** If a dual pass commits r tokens and the following B step commits four, the cycle costs three model evaluations. It beats four tokens per evaluation only when r > 8, assuming a complete cycle, equal costs and no tails. With two concurrent devices it can beat two serial B rounds when r > 4 under ideal overlap. In a 16-token block a dual step writing at least 12 and one B step finishes in three calls. Measure tail effects explicitly. A-only and B-only adaptive commitment controls must use the same work accounting.

**Two safer variants.**

* For approximate acceleration, keep the ordinary B commits and add only agreements also unchanged from the preceding B prediction on that block. Cap extras at two or four, exclude stop markers from extras, and compare with B-only temporal stability. This changes the trajectory and requires grading.
* For exact greedy acceleration, draft future groups of four using agreement and B ranks. Evaluate B on the actual starting state and the draft intermediate canvases in a batch. Accept the longest sequence for which each proposed next state equals B's actual successor from the preceding verified state. At the first mismatch take B's computed successor and discard all later drafts. Induction gives the same output as serial B under deterministic state-only updates and identical numerical decisions. Batching can change near-ties. Require exact regression tests. This can reduce sequential rounds while increasing work. Compare against [SPOT](https://arxiv.org/abs/2610.22543) and [parallel speculative decoding](https://arxiv.org/abs/2605.15609) before attributing any benefit to checkpoint agreement.

### Two optimizations that preserve the selected answer under stated assumptions

1. **Stop after a completed block containing EOS.** The [evaluation harness](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/eval.py) truncates at the first EOS. Once every position up to it is immutable, no later write can affect the returned string. Keep future masked blocks present until then. Using only token 126081 and charging through the end of its first block, the archived traces imply 58.15 steps for B16, 57.59 for A16 and 116.21 model passes for F16. The conservative cascade falls from 114.51 to 106.01 passes while charging all 64 for A256. Do not rely on an end-of-turn ID unless the active tokenizer and harness actually stop there. This optimization does not preserve the unused suffix or a 64-frame diagnostic trace.
2. **Reuse exact states.** On the 134 questions that reach F16, compare its pre-step canvas against the earlier A16 and B16 canvases at the same step. Out of 8,576 states, 1,003 match both, 657 only A and 1,370 only B. Caching eligible distributions could therefore save up to 4,033 checkpoint calls across these prompts, about 3.06 per question over the entire set. Cache keys must include the identical checkpoint, prompt, canvas, mask, numerical settings and step-dependent inputs. Count memory and transfer overhead. The saved commit logs establish equality of input states and do not contain reusable full logits. This calculation is separate from EOS stopping.

## 5. Decision sequence for new experiments

1. **Validate the selector.** Use fresh arithmetic questions with no overlap with the five exemplars, exploration, fitting or calibration. Freeze two policies with B256 versus F16 last. Evaluate B16, unconditional F16, the three-path cascade, both four-path cascades, and B-only diverse trajectories at comparable mean work. Include a randomized order control and an ordinary repeated-answer vote. Use the same prompts and seeds. The B256 control is cheaper. Spend the difference on additional standalone verification for a budget-matched comparison and report the cost frontier.
2. **Measure order interventions.** Start with 256 development questions sampled without looking at grades. Track the share with a permissible swap, exact reconvergence, and conditional paired flips. If only a few flips occur, use this as engineering evidence and estimate needed sample size before expansion. Compare the probe score with actual benefit on independent development folds. [Prism](https://arxiv.org/abs/2602.01842) provides a search and self-verification baseline. [Reward-guided stitching](https://arxiv.org/abs/2602.22871) combines reasoning across trajectories. Here a single order intervention leaves completion to B.
3. **Measure speed separately.** Compare B, EOS-stopped B, literal agreement, capped stable agreement, B-only stability and verified speculation at block sizes 16 and 256. Record flexible and strict accuracy, newly introduced failures, wall time p50/p95, end-to-end throughput, sequential rounds, model evaluations including discarded branches, peak memory and GPU-seconds. Warm up, synchronize, repeat and randomize order on the same hardware. Use per-prompt paired intervals. Give approximate acceleration a predeclared noninferiority margin. Exact modes must match every baseline response.
4. **Test transfer.** For instruction following, freeze prompt-derived constraint extraction. For code, verify public behavior and never select by hidden tests. Evaluate at least one new checkpoint pair. For outputs with multiple valid phrasings, a text repeat is a poor equivalence test. Use verifiable public behavior or abstain.

**Power and interpretation.** With one prespecified one-sided 5% test and 80% power, a rough paired design requires n ≈ (1.645 + 0.842)² q / δ² for flip rate q and net gain δ, both as fractions. At q = 0.05, a one-point gain needs about 3,100 independent questions. At q = 0.03, a 0.3-point gain needs about 20,600. Use an upper planning estimate for q, allow for multiplicity and verify with exact power before a confirmatory run. The observed four-question edge over the cheaper policy is an especially weak basis for claiming that averaging is necessary.

**Implementation surface.** Use the existing [sampler](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/sampler.py), [trace utilities](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/trace.py) and [harness](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/eval.py) in the dllm environment. Current early/late windows fall back to A, so explicitly designate B as the base. The fixed transfer schedule and fixed-length trace check require an adaptive mode. Keep all existing modes intact. For each branch log document and prompt hashes, pre-state hash, model, selected positions and tokens, raw gate features, stop reason, work counters, output and post-hoc grades separately. Do not compare divergences as same-state evidence after paths split. No launch command for an unimplemented mode is implied.
