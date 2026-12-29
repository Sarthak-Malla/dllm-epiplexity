# 05 — Implementation notes (intentionally codebase-agnostic)

[Home](README.md) · [Previous](04_worked_examples.md) · [Next: Caveats](06_caveats_and_failure_modes.md)

## 1. Scope and integration boundary

The source repository has not been inspected. The following is a conceptual integration plan based on Appendix S.1 and Algorithm 1 of the updated report, not a patch, proposed file structure, or assertion about existing function signatures.

The smallest useful change is a new optional projection/fusion path operating **after the two model forward passes and before master selection**. It receives the native probabilities, existing logical-to-native mask correspondence and eligible mask regions. It returns fused rows on the master's vocabulary and, optionally, alignment metadata.

| Existing responsibility (as described in report) | Proposed treatment |
|---|---|
| Master canvas and prompt | Retain |
| Auxiliary reconstruction by committed runs | Retain |
| Logical/native position bookkeeping and Dream logit offset | Retain and verify |
| Native model forward passes and probability conversion | Retain |
| Current exact / first-piece / anchor projection | Keep as baseline; bypass for primary SA-CTCA path |
| Bidirectional span search and monotonic alignment | Add |
| Coverage-aware fusion and sparse marginalization | Add |
| Existing model weight calculation | Retain where compatible; start equal weights |
| Top-K confidence and commitment | Retain for initial variant |
| Consensus gating | Adapt only as separate ablation |

Do not assume the current vocabulary projection is a drop-in span fusion helper: the proposed method needs full probabilities at multiple native mask rows and a region-level view. If the code already reduces the auxiliary output to master vocabulary rows immediately, the new path must operate before that reduction.

## 2. Minimal pseudocode

Names below are conceptual placeholders. The loop is written to clarify data flow, not to prescribe new APIs or refactor the repository.

```python
for t in decoding_steps:
    # Keep existing state construction and model-specific prediction logic.
    aux_view, mask_correspondence = reconstruct_from_master(master_state)
    p_m = predict_master(master_state)
    p_a = predict_auxiliary(aux_view)

    if use_span_alignment:
        fused = p_m.copy()  # unmatched slots remain master-only
        for region in eligible_mask_regions(master_state, mask_correspondence):
            edges = discover_exact_span_matches(p_m, p_a, region)
            path = select_monotonic_alignment(edges, region)
            for edge in path.matched_edges:
                # Sparse normalized auxiliary mass on master token tuples.
                projected, Z_m, Z_a = project_matched_tuples(edge)
                if not valid_coverage(Z_m, Z_a):
                    continue
                lam = w_aux * alignment_reliability(edge) * min(Z_m, Z_a)
                for slot, aux_marginal in marginalize(projected, edge):
                    fused[slot] = (1 - lam) * p_m[slot] + lam * aux_marginal
    else:
        fused = existing_ctca_fusion(p_m, p_a, mask_correspondence)

    # Keep the existing legal commitment policy and schedule.
    master_state = existing_commit(master_state, fused, K[t])
```

In practice, avoid copying every row if only eligible rows need to be updated. Use the existing dtype, device, batching, sampler, and mask filters. The native model-specific logit shifts must occur before gathering token scores. Use each model's actual native row index, not the absolute master token index, when querying auxiliary probabilities.

## 3. Data required by the new path

The algorithm needs only these logical pieces of information, not a particular object or class layout:

- Native probabilities or log-probabilities for unresolved positions in both models, including full-vocabulary lookup for candidate token IDs.
- Which master slots are unresolved and currently eligible for commitment; which contiguous runs are separated by committed anchors or restricted block boundaries.
- The correspondence from logical mask indices to native master and auxiliary prediction rows.
- A tokenizer interface able to decode and verify candidate spans without losing whitespace or special-token information.
- Scheduled $K_t$ and model weights; optional diagnostics to record candidate coverage and alignment choices.

Each match edge can conceptually contain `(master_start, aux_start, master_length, aux_length)` plus deduplicated matched tuple pairs or decoded-string groups and their scores. A DP backpointer needs only the previous state and selected edge. Avoid allocating a full cross-vocabulary or joint-span tensor.

## 4. Efficient candidate discovery

Exhaustive top-$k$ enumeration over length $L$ costs up to

$$
\sum_{\ell=1}^{L}k^\ell
$$

spans at one interior starting position, per model. For $k=10,L=3$, this is 1,110. With one 256-mask run, two models produce up to $2[256(10)+255(100)+254(1000)]=564{,}120$ candidates before matching. That is not a reasonable default at every timestep.

A bounded implementation should:

- Cache verified single-token decode/retokenization proposals for both tokenizer directions, with context-sensitive validation at use time. A cached decomposition is a proposal, not proof of contextual validity.
- Take top-$k$ seeds from both models, retokenize them across the boundary, and gather scores for those IDs from native rows. Supplement with a small multi-token beam in both directions.
- Index candidates by start position, length and exact decoded key; join by key rather than compare every candidate pair.
- Limit start-position comparisons by a band, or use exact-match indexing with a band only during DP. Preserve an unrestricted fallback when the band fails.
- Accumulate matched auxiliary tuple mass into master marginal rows with sparse indexed sums; keep probability arithmetic stable and avoid repeated Python/CPU transfers when profiling indicates they dominate.

If the beam retains at most $B$ candidates at each length, the number of retained seed spans is on the order of $(n_m+n_a)LB$ plus single-token seeds. Building that beam may examine roughly $Bk$ expansions per length/start, and scoring retokenized counterparts at multiple possible starts introduces further work. Candidate matching and the DP are separate costs.

The unbanded DP has $O(n_mn_a)$ states and at most $L^2$ span-length transitions per state, plus gaps, once edge scores are available. A band of width $W$ reduces the number of states to roughly $O(n_m W)$ for equal-sized runs. This does not bound tokenizer work or candidate construction by itself. The same forward-pass count does not imply equal wall-clock latency.

## 5. Recommended first configuration

| Parameter | Provisional starting point |
|---|---|
| Top-k single-token seeds | 10 |
| Maximum span length on either side | 3 |
| Multi-token beam width | 16 |
| Logical start-position band | ±3 masks |
| Nominal master / auxiliary weights | 0.5 / 0.5 |
| Alignment reward threshold | 0.5 (illustrative, not calibrated) |
| Gap / shift penalties | 0 initially |
| Alignment reliability $g$ | Binary acceptance initially |
| Unmatched policy | Master-only |
| Alignment frequency | Every decoding step |
| Commitment | Existing independent top-K |

All are experimental defaults to sweep, not tuned hyperparameters. The proposed band may miss large cumulative shifts. Consider initially testing unbanded alignment on small runs to check whether banding changes the selected path.

## 6. Incremental integration

First, build tiny synthetic tests for candidate matching, DP and marginalization without invoking models. Next, plug the exact-only path into a small two-model run and verify row indexing, mask counts and no extra forward passes. Compare against current CTCA with the same master assignment, schedule and evaluation settings. Only after that add adaptive weighting, a relative-anchor fallback, span-level JSD or atomic group commitment.

A hybrid fallback to current CTCA at unmatched positions is possible as a separate experiment, but it can reintroduce the same positional errors that the gap was meant to avoid. Do not apply current CTCA and span projection to the same row unless a new explicit mixture with nonduplicated mass is designed.
