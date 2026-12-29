# 07 — Evaluation and test plan

[Home](README.md) · [Previous](06_caveats_and_failure_modes.md) · [Next: Sources](08_sources_and_design_decisions.md)

## 1. Scientific hypotheses

- **H1:** Bidirectional exact span matching recovers useful probability evidence lost by one-token vocabulary transport.
- **H2:** Monotonic alignment with gaps reduces false positional disagreement relative to same-index span matching.
- **H3:** Coverage-aware auxiliary weighting limits harmful corrections when matches are sparse or ambiguous.
- **H4:** Improved alignment can improve commitment quality and downstream performance at the same number of model calls, although extra alignment latency is expected.

These hypotheses are falsifiable; the current report does not validate them.

## 2. Staged ablations

| Variant | Change | What it tests |
|---|---|---|
| S-m / S-a | Each model standalone | Native baselines |
| C0 | Current CTCA projection, unchanged | Strongest direct baseline for the new method |
| C1 | Exact single-token same-index matching, master-only otherwise | Effect of removing approximate vocabulary fallback |
| C2 | C1 + bidirectional multi-token span proposals at corresponding starts; resolve overlaps greedily | Multi-token composition without a full shift search |
| C3 | C2 + monotonic DP with gaps and off-index starts | Contribution of spatial alignment |
| C4 | C3 + coverage-aware weights | Proposed primary SA-CTCA system |
| C5 | C4 + aligned JSD / adaptive weighting (separate runs) | Selection and confidence extensions |
| C6 | C4 + atomic span commitment | Whether joint commitment helps |

For C1–C3, compare fixed auxiliary weights with C4's coverage-aware weights, with hard minimum support/validity checks in all versions to avoid undefined projections. C2 must still disallow reuse within its selected matches; a deterministic score-ordered greedy non-overlap policy is a reasonable control, not an exact alignment. For C3 and C4, use identical candidate generation and alignment rewards so the weighting effect is isolated. Also consider the conservative matched-mass-preserving fusion variant and an optional hybrid CTCA fallback as separate ablations.

Run both LLaDA-as-master and Dream-as-master. Bidirectional proposal search does not eliminate master asymmetry: the master still fixes the canvas, output tokenizer, commitment order and final generated length.

## 3. Unit tests before model inference

| Test | Expected outcome |
|---|---|
| 1:1 exact text | Valid edge, projection mass preserved |
| 1:2 master ` playing` / auxiliary ` play` + `ing` | Auxiliary product 0.72 in Example 1 |
| 2:1 reverse direction | Both master marginals receive span evidence |
| 2:2 differing splits | Exact decoded match despite different token boundaries |
| No shared candidate | Master rows unchanged; no division by zero |
| Positional shift | Later aligned token may use a different logical start |
| Conflicting spans | DP selects non-overlapping path; no auxiliary row reused in selected edges |
| All edges below threshold | Gap-only path possible; no forced match |
| Repeated token or punctuation | Deterministic tie-breaking; ambiguity logged |
| Duplicate discoveries | Coverage unchanged; no duplicate mass |
| Multiple master tokenizations for same string | Auxiliary mass allocated once; projected tuple weights sum to one |
| Candidate outside other model's top-k | Score recovered via full native row lookup when legal |
| Committed/padding/block boundary | Illegal candidate rejected |
| Leading whitespace, UTF-8, special IDs | Correct round-trip or explicit rejection |
| Invalid/underflowed matched scores | Stable computation or master-only fallback |
| Weight limits | $\lambda=0$ yields native master rows; fused row sums are 1 |
| Small brute-force reference | Sparse marginalization agrees with explicit joint mixture |
| DP reference | On tiny regions, DP score agrees with enumerated legal paths |
| Fixed commitment budget | Exactly $K_t$ eligible master slots committed at each step |
| Auxiliary reconstruction | One mask per unresolved master slot after retokenization |
| Native index offset | Synthetic logits identify the expected token at each actual native mask row |

These tests should use tiny synthetic tokenizers/distributions initially. Then repeat boundary and indexing cases on the actual LLaDA and Dream tokenizer implementations. In particular, verify whether the illustrative word splits exist before using them as model-specific regression examples.

## 4. Alignment diagnostics

At each timestep (or a sampled subset to reduce logging overhead), record:

| Metric | Definition / interpretation |
|---|---|
| Matched master-slot fraction | Master slots consumed by selected match edges / eligible master slots |
| Matched auxiliary-slot fraction | Corresponding quantity on auxiliary grid |
| Span arity histogram | Counts of selected 1:1, 1:N, N:1, N:M and gaps |
| Shift distribution | Signed difference between aligned logical start indices |
| Matched probability coverage | $Z_m,Z_a$ for each selected edge; distinguish from slot coverage |
| Effective auxiliary weight | Distribution of $\lambda$, including zero-weight positions |
| Alignment ambiguity | Best-path versus alternative-path score where feasible |
| Decision changes | Master top-1 changes caused by fusion, separated by arity and timestep |
| Selection changes | Difference in committed indices from master-only decision on the same state |
| Unmatched and rejected reasons | No match, low score, boundary failure, zero mass, band restriction, etc. |
| Cost | Model calls, native sequence lengths, alignment time, total latency, throughput and memory |

These are diagnostic signals, not necessarily ground-truth correctness metrics. If possible, construct a small controlled alignment benchmark using known text and the actual tokenizers. For fully known clean text, exact byte-span overlap is observable. Mask portions of that text to test recovery under known underlying correspondence, while recognizing that a real generative run may choose an entirely different continuation.

For end-to-end generation, alignment “ground truth” is generally not available before the final completion. Use human/controlled analysis of sampled cases, not automatic claims that all selected spans are correct. Avoid deriving alignment quality solely from the model's own confidence.

## 5. Task-level evaluation

Reuse the updated report's local evaluation configurations when comparing to its existing results. The report lists these settings:

| Benchmark | Max new tokens / steps / block size | Few-shot / batch | Metric |
|---|---|---|---|
| GSM8K | 256 / 64 / 16 | 5 / 16 | Flexible-extract exact match |
| HumanEval | 768 / 384 / 768 | 0 / 4 | Pass@1 |
| MATH500 | 512 / 256 / 512 | 0 / 4 | Corrected EM and Math-Verify |

Compare like-for-like local settings, including prompt templates, temperature, schedules, block eligibility, EOS behavior, evaluation harness version, dataset splits and randomness. The report's upstream numbers use different settings and should not be treated as matched-budget controls. A new alignment policy restricting cross-block lookahead must be documented when compared with the current CTCA baseline.

Use paired per-example outcomes and uncertainty intervals where feasible; the test sets contain 1,319 GSM8K items, 164 HumanEval problems, and 500 MATH500 items. Tune candidate limits and thresholds on held-out validation data rather than optimizing against the final test outcomes. Report both accuracy and cost, including per-master results rather than only choosing the best master post hoc.

## 6. Useful negative controls

- Replace span matches with equal-length same-index matches to check whether the benefit is truly from spatial alignment.
- Compare DP against greedy matches with identical candidate sets and weights.
- Compare the two proposal directions independently and jointly to quantify each contribution.
- Test multiple span lengths, beams and bands; measure how much accuracy or coverage is sacrificed by pruning.
- Evaluate alignment by denoising stage, since early predictions may be much less reliable than late ones.
- Compare the same number of model calls and separately report wall-clock cost. If conditional extra forward passes are explored, report them as a different compute budget.

## 7. Success criteria

A credible positive result should establish more than an overall score increase: show that multi-token or shifted alignments occur, that the implementation handles them without mask-budget violations or probability-mass errors, and that the observed gain survives appropriate ablations and a reasonable runtime budget.

A negative result is informative if coverage remains low, alignment is unstable or gains do not survive controlled comparisons. It would indicate that lexical span matching is insufficient or that stronger joint/contextual evidence is necessary. Do not infer positional misalignment as the cause of a baseline failure without direct evidence.
