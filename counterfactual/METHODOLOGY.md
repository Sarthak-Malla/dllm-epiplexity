# Counterfactual evaluation of commitment decisions

## Target

A masked decoder chooses positions, values and timing. We ask whether observations from a second checkpoint improve decisions about editing a primary decoder's commitments. The primary decoder B proposes a set of assignments at a partially filled canvas s. A observes that same canvas. A grade is available only after completion.

For binary terminal reward R, continuation policy π, and action a, define

    Qπ(s,a) = E[R | start at s, force a, then continue with π]
    Δπ(s,a) = Qπ(s,a) − Qπ(s,B(s))

Use identical prefixes and continuations for both branches. With fixed greedy decoding and grading, the observed paired difference is a fix (+1), break (−1), or unchanged (0). A stochastic policy would require matched repeated draws. A zero difference can hide substantial text changes. Delay includes a compensating commitment on the next step, so its effect includes the changed schedule.

## Three claims to test in order

1. **Opportunity.** Estimate how often a feasible edit changes correctness, counting fixes and breaks separately. A prompt with any sampled fix shows a reachable improvement. Searching several branches with the grade in hand overstates what a deployed policy could select.
2. **Incremental information.** Compare prediction of the same signed outcomes from B features against B plus A features on held-out prompts. A useful signal should lower prediction error and yield better actions. Conditional information depends on the specified features. Given the entire state and deterministic models, A is a function of that state. A predictive gain over a limited baseline cannot establish an information-theoretic necessity for A.
3. **Exploitation.** Freeze the policy and test whole generated answers from independent starting prompts. Repeated edits induce new states. Summing isolated effects cannot estimate sequential performance. Compare accuracy, model calls, GPU-seconds and latency with B alone, a B-only controller, random edits and a B-only alternative using the same compute. Include all failed and successful baseline outcomes.

## Identification and evaluation

Draw reference states independently of A. Use B-only eligibility, randomize the target and pair actions on the same prefix. Agreement and disagreement are measured strata. Differences between those strata are observational. The forced action contrast at a fixed state is causal for the chosen continuation. Normalize within each prompt before averaging over prompts, keep tasks separate, and cluster uncertainty by prompt. Never use the final length, correctness group, future states or intervention grades as decision features.

Only the observed actions, checkpoint direction, prompt population and sampler are covered. Failure to detect useful information motivates stronger controls, further data or a different model pairing. It cannot establish a universal impossibility. Robust B-only improvements remain valuable even if A adds no measurable benefit.

## Separating timing from token choice

Start at a saved reference state. Withhold one commitment, compute the next predictions without it, then restore its original token alongside four new commitments. Comparing the resulting grade with the untouched reference measures a change in conditioning schedule while fixing the target token. To isolate token value, keep this delayed position and schedule fixed and use B's refreshed argmax there. Letting the decoder freely choose five positions separately tests the requirement to commit the target immediately.

For propagation, align continuation steps by offset from the intervention. Compare top predictions and entropy only at positions masked in both branches. Distinguish an identical intermediate canvas from identical final text. Record how many trajectories remain comparable at each offset. Report final correctness separately from prediction divergence.

## Evidence across tasks

Keep benchmark-specific effects separate. Prior GSM8K and HumanEval results may motivate hypotheses. Neither task can establish a general decoding rule by itself. An intervention can change the next prediction on both tasks while affecting final grades on only one. Count discordant grades and report uncertainty by prompt. Carry a sparse result forward as unresolved. Freeze the schedule, control comparisons and grader before independent validation, and retain no-edit prompts. Any change after observing scores requires new data for confirmation.

The prospective validation entry runs the frozen checkpoint in evaluation and inference modes with gradients disabled. A separate regression on earlier saved data estimates diagnostic predictive value. Its coefficients are not loaded into decoding.

## Block length and commitment rate

Pair the same prompts across configurations. A block controls which masked locations compete. Commitments per forward pass control how often those predictions can condition on newly revealed tokens. At a shared block boundary, defer one of the proposed assignments and restore its exact value on the next step. Hold prior committed-token count fixed when varying the number of commitments per step. At one commitment per step, deferral leaves the canvas unchanged and the compensating step commits two tokens. Treat that case as a separate batching control.

Compare each edit with the baseline within each configuration before contrasting paired effects across configurations. Report changes to outputs and changes to grades separately. Larger commitment counts reduce forward passes. A comparison at fixed generation length measures sensitivity under different compute budgets. Identical states can reuse deterministic predictions within a configuration. Distinguish executed forward passes from logical calls per policy.

## Temporary conditioning of a frozen receiver

For a question q and external note h, let the receiver commit its own predictions using (q,h) for the first t forward calls. Rebuild the original input q for every subsequent call, preserving only the receiver's output canvas. Each call recomputes the full sequence. No provider sets output tokens. Compare the terminal grade with the same receiver under zero exposure and continuous exposure. For any fixed h, the finite and continuous branches must agree through t.

Within each question, match tokenized prompt lengths for a checked note, a minimally corrupted result and a checked note about another problem. Hold the commitment schedule, model, decoding policy, output limit and grader fixed. The bare prompt is shorter. Report the content contrasts separately from the bare-prompt contrast. Measure propagation on positions still masked in both branches at withdrawal and score all prompts, including early terminations. Report how often the decoder actually made an unassisted call.

Reference-derived notes test susceptibility to information. A test of cross-model transfer requires independently generated notes, a self-generated control, measured provider cost and unseen evaluation examples.

## Separating format from example content

Cross a free assistant response and a fixed opening Python code fence with four user contexts. Use the bare problem, a function call, the call with a checked result and the call with a perturbed result. Keep the opening in the prompt throughout decoding and restore it when grading. Remove the example after four forward calls. Compare the probability of syntactically valid code and the probability of passing the two unused assertions over all questions. The correct versus incorrect contrast holds the call and token length fixed. Adding a call or result also changes prompt length.

For a separate retrospective timing diagnostic, identify the first explicit numeric operator in the completed baseline by text position. Replay the same baseline to the beginning of its 16-token block. Expose either the checked or corrupted equation for the four calls that populate that block. Compare with initial exposure of equal duration and with the bare baseline. Report coverage separately. This design uses hindsight. A deployable trigger must be evaluated separately without access to future tokens.

## Cross-model scoring of intact blocks

At a shared masked canvas s, B generates several complete alternatives for one 16-token block by varying how many positions it commits per step. Deduplicate them. Denote candidate i by (L_i, R_i), with eight tokens in each half. Only the original candidates can enter the answer. B continues decoding after selection.

A sees s with L_i filled and the right half masked. In one call it can score every R_j at the hidden positions. Repeat with the right half visible. For model M, define

    f_M(R_j | L_i,s) = mean over right slots t of log p_M(R_j[t] | s,L_i)
    C_M[i,j] = (f_M(R_j | L_i,s) + f_M(L_i | R_j,s)) / 2
    H = I − 11ᵀ/n
    d_M[i] = (H C_M H)[i,i]

The score is a reconstruction statistic. Simultaneous predictions at masked positions give no exact joint likelihood. Each matrix requires 2n model calls. Off-diagonal entries measure how readily one candidate's half can be predicted from another's. Such combinations are never committed. Select the intact block with largest d_M. Use native B on a top tie within 1e−6. Floor probabilities at 1e−30 before logs.

**What is guaranteed.** Adding arbitrary row and column effects leaves the centered matrix unchanged because H1 = 0. Thus a half that is easy to predict under every partner receives no credit from that additive effect. For n = 2 both diagonal entries are identical after centering. Require at least three distinct left halves and three distinct right halves and keep the native block otherwise.

**What remains empirical.** Internal consistency can favor a repetitive or confidently wrong block. A coherent but unusual pairing can also score highly because its mismatches are especially poor. Neither centering nor high reconstruction scores imply correct answers. Measure terminal grades with identical B continuations. Compare A and B using the same candidate set, masks, scoring formula and call budget. Include raw diagonal scoring to isolate the value of centering.

### Evaluation of the block scorer

Assign one interior block before decoding. Use native B at four commitments per call up to that block. Branch locally with four, two, one and eight commitments per call, preserving first occurrence on deduplication. Generate every distinct suffix with native B. Independently repeat the native path and require identical token IDs. A separate standalone A run supplies a reference grade. A slower B control uses two commitments per call for up to eight blocks from the intervention point.

For an already finished prompt or a proposal containing a stop marker, retain native B for both selectors. Apply the same fallback on inadequate diversity. Keep all prompts in paired tests. Separate the best attainable grade on eligible forks with fallback elsewhere from the best grade across every proposal, including those rejected by the filters. Both use terminal labels only for retrospective analysis. The uniform baseline averages over distinct proposals before the filters. Report the contribution of each fixed schedule separately.

Each diagnostic executes several policies. Total model calls and device timings describe the entire diagnostic. To estimate a single scorer's cost, add the shared B prefix, all four proposals when reached, only that scorer's reconstruction passes and the selected suffix. Compare with the independently recorded native baseline and the slower B control. Stage sums estimate execution time and do not measure standalone deployment latency.
