# 06 — Caveats, failure modes and open questions

[Home](README.md) · [Previous](05_implementation_notes.md) · [Next: Evaluation](07_evaluation_and_tests.md)

## 1. Fundamental limits

| Issue | Why it matters | Initial mitigation / future direction |
|---|---|---|
| Linguistic alignment is latent | Masks do not identify the final text. Several alignments can be plausible, or no shared completion may exist. | Treat matches as hypotheses; allow gaps; recompute each step. |
| Product of marginals | $p(u_1)p(u_2)$ may over- or underestimate the joint probability when masked predictions are dependent. | Label it a surrogate. Optionally score selected spans with conditional extra passes in a separate compute budget. |
| Exact text is not semantic equivalence | Synonyms, paraphrases, differently formatted equivalent math, or logically equivalent code may not match. | Restrict primary claim to lexical alignment; keep semantic fallback separate. |
| Same mask budget is not equivalent context | Auxiliary and master see different native tokenizations, possibly different prompts and native sequence lengths. | Preserve native input handling; do not claim a common exact conditional distribution. |
| Fixed master slots | The master cannot freely insert additional tokens to realize any auxiliary proposal. | Only transfer spans that fit current legal unresolved master slots. |

A true joint distribution over final completions would require accounting for future denoising states and the model-specific transition process. Additional conditional forward passes may provide better compatibility scores, but do not automatically recover that full joint distribution. Autoregressive byte-level exactness results cannot be transferred directly to arbitrary partially masked diffusion states.

## 2. Search and alignment bias

**Finite candidate search.** Top-k seeds, canonical re-encoding, beam width, maximum span length and position band can miss real correspondences. Both proposal directions improve coverage but do not make the search exhaustive. A tokenizer may admit several valid tokenizations; canonical encoding finds at most one in a given context.

**Length bias.** Raw probability products often decrease with span length. Geometric means partially compensate when ranking alignments but are not probability mass. The reward multiplier $(r+s)$ may favor long spans; its threshold may favor short high-confidence matches. Compare alternative rewards and span-length histograms.

**Best-path bias.** The DP chooses the alignment whose best available matches look strong. Repeated words (e.g. ` the`), common punctuation or short substrings can create accidental matches at unrelated positions. A maximum over many candidates can be optimistic. A monotonic path with no overlap prevents one kind of reuse but does not prove that its matches are linguistically correct. Track alternative-path ambiguity, and study shift penalties, coverage-based rewards or soft path inference.

**Gap bias.** Gaps prevent forced matching but can lead to an almost entirely master-only ensemble. Gap penalties may force bad matches; zero penalties may over-abstain. In an unmatched slot, missing aligned evidence is not proof that the auxiliary opposes the token. Conversely, it is not proof of agreement either.

**Committed anchors.** The first version aligns within contiguous unresolved regions and does not cross committed text. This avoids altering committed state, but prior wrong commitments can prevent useful future matches. The auxiliary view is conditioned on the master's committed decisions; independent trajectory diversity is not preserved.

**Block restrictions.** The primary conservative design does not cross active block boundaries. The updated CTCA report allows its lossless first-piece route to check later masked blocks; the proposed first span-aware variant may therefore have less lookahead. A later variant could use read-only lookahead while still enforcing current commitment eligibility. Compare fairly and document the change.

## 3. Probability and weighting caveats

- Coverage must be computed separately for each selected fixed-length edge, on deduplicated token tuples. Summing over different lengths or positions can double-count overlapping events and produce invalid mass.
- Tokenizer aliases must not replicate auxiliary probability. Allocate each decoded string's mass once across its master representations. A proportional allocation is master-biased; canonical allocation is also biased.
- Conditional normalization on a tiny matching set can manufacture confidence. Coverage weighting mitigates this but does not remove selection bias. Low master coverage may also prevent the auxiliary from correcting the master; this is a real tradeoff.
- The proposed mixture redistributes some probability from unmatched master tuples within a matched span. This is not the same as treating every unmatched alternative neutrally. The matched-mass-preserving variant addresses this at the cost of weaker corrections.
- Confidence from heterogeneous models is not necessarily calibrated across different vocabulary sizes, temperatures and denoising states. Equal step budgets and equal nominal weights do not solve calibration.
- JSD on projected distributions can reflect projection/search artifacts rather than genuine disagreement. Compute agreement only on well-defined comparable events; report coverage and raw confidence separately.
- Agreement itself is not correctness. Both models can confidently prefer the same wrong span. The existing irreversible master commitment risk remains.

## 4. Tokenization and state edge cases

| Edge case | Required behavior or test |
|---|---|
| Leading spaces or tokenizer word markers | Preserve decoded bytes/text; do not compare raw vocabulary spelling across tokenizers. |
| Unicode and byte fallback | Avoid replacement-character collisions; validate lossless equivalence. Reject uncertain fragments if raw bytes are unavailable. |
| Tokenization depends on adjacent text | Verify contextual round-trip around known boundaries where possible. Canonical standalone encoding may be wrong. |
| Special / mask / padding IDs | Exclude from normal text span matching; preserve the sampler's native policies. |
| EOS or stop strings | Handle explicitly according to current sampler. Fixed-budget assumptions may need qualification if early termination is enabled. |
| Zero-length decoded tokens | Do not use as ordinary text span matches. |
| Multiple token IDs decoding to same string | Deduplicate by ID tuple and allocate mass once per decoded string. |
| Span crosses a committed slot | Reject in initial variant. |
| Span exceeds the legal region or model context | Reject and fall back. Auxiliary length may expand after reconstruction; enforce native context limits. |
| Dream's logits predict from preceding position | Apply existing offset before any alignment/probability lookup. Verify the last legal prediction row. |
| Empty candidate set, zero mass, NaN or underflow | Use master-only rows and record diagnostics; native invalid rows themselves require explicit error handling. |
| Different prompts or chat templates | Use native prompt context, align only generation positions. |

The current report describes decoding contiguous committed runs and retokenizing them. This need not equal canonical tokenization of the complete final text when tokens across previously separated runs merge. SA-CTCA should not silently assume exact equivalence at run boundaries; inspect actual tokenizer behavior and log invalid cases.

## 5. Commitment and trajectory caveats

Marginalizing a joint span distribution does not guarantee that the individually most likely tokens form a plausible joint span. The first variant deliberately keeps independent top-K master commitment so that experiments isolate alignment. A later atomic commitment variant needs non-overlapping groups, a utility comparable across lengths, exact master-slot accounting and singleton fallback. It must not violate $K_t$ even when a desired multi-token group is larger than the remaining budget.

When a master token matches multiple auxiliary masks, only the master commits. The auxiliary mask count is rebuilt from the master and decreases by the same scheduled count, while the number of committed native auxiliary pieces may differ. Do not permanently consume auxiliary masks based on hypothetical span alignment. Recompute from the new state.

## 6. Compute and deployment caveats

The approximate method requires no additional model calls relative to two-model CTCA, assuming full native probability rows are already available. But it adds candidate generation, tokenization, decoding, alignment, sparse aggregation, synchronization and memory use. Running all of this in Python at every timestep may be slow, particularly for long coding canvases. Profile before optimizing and before claiming matched latency. Native auxiliary sequence expansion can also alter forward-pass cost.

The original report's local results are encouraging but not causal evidence for the positional-misalignment hypothesis. GSM8K degradation could result from model calibration, prompt differences, vocabulary transport, scheduling, output style or other factors. SA-CTCA might improve, degrade or leave task performance unchanged. Synthetic correctness tests cannot establish benchmark gains.

## 7. Claims we should avoid

- “SA-CTCA exactly aligns heterogeneous diffusion trajectories.” It estimates lexical span correspondences under a bounded search.
- “The span probabilities are exact.” They are products of marginals unless a separate joint model is defined.
- “The search is exhaustive.” It supports all local arities up to a bound, not all candidates or paths outside that bound.
- “No extra inference cost.” The intended forward-pass count is unchanged; runtime and memory may rise.
- “The current code already works this way.” Only the updated report was reviewed, not the source repository.

The main unresolved research question is whether noisy token marginals contain enough reliable signal to infer useful span alignment early in diffusion, before meaningful shared text has been committed.
