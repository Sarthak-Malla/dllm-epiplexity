# 08 — Sources, decisions and research status

[Home](README.md) · [Previous](07_evaluation_and_tests.md)

## 1. Primary source: current research report

Sarthak Prasad Malla, Jian Kang and Qiang Sun. *Trajectory-Space Soft Ensembling: Generalized Multi-Model Distribution Fusion for Discrete Diffusion Language Models*. Report dated 18 December 2026, supplied as `dLLM__Ensembling-2.pdf`.

Relevant sections:

| Location | What it supports |
|---|---|
| Section 3.1, p. 4 | Master canvas, mask schedule and heterogeneous alignment problem |
| Sections 3.2–3.4, pp. 4–5 | Convex value-space fusion, confidence-based top-K selection and adaptive weighting |
| Algorithm 1, p. 6 | Master-controlled commitment loop |
| Table 1, p. 7 | Local standalone and CTCA results under listed settings |
| Appendix S.1.1, p. 8 | Auxiliary-view reconstruction and equal unresolved mask correspondence |
| Appendix S.1.2, p. 8 | Logical-span overlap, native logits conventions and spatial projection |
| Appendix S.1.3, p. 9 | Exact decoded match, lossless first-piece route, relative-anchor fallback and normalized projection |
| Appendix S.2, pp. 9–10 | JSD agreement gating |

These notes use the December report as the source of truth for current CTCA. The older 17 November 2026 draft (`dLLM__Ensembling.pdf`) described a different spatial overlap formulation; it should not be used as if it were the current implementation. Some of the December report's main text still discusses mismatched initial sequence lengths, while the specified two-model setup and Appendix S.1.1 give both models the same initial mask budget and preserve equal unresolved mask counts through reconstruction. The present notes adopt that corrected setup explicitly.

## 2. Current reported empirical context

The following values are taken from Table 1 of the December report. They are reported results, not reproduced or independently validated here.

| Local arm | GSM8K | HumanEval | MATH500 corrected EM | MATH500 Math-Verify |
|---|---:|---:|---:|---:|
| LLaDA standalone | 67.70 | 18.29 | 16.0 | 19.8 |
| Dream standalone | 62.70 | 26.83 | 20.8 | 22.8 |
| CTCA projection, LLaDA master | 63.15 | 35.98 | 25.0 | 32.4 |
| CTCA projection, Dream master | 66.11 | 31.71 | 18.8 | 25.2 |
| Best projection minus best standalone (pp) | -1.59 | +9.15 | +4.2 | +9.6 |

The report also includes union variants (both 61.87 on GSM8K, timeout on HumanEval, unavailable MATH500 results). Upstream results are not directly comparable because decoding and evaluation configurations differ. The benchmark table motivates preserving the current projection as a baseline, not a claim that SA-CTCA will improve it or that misalignment caused the GSM8K result.

## 3. Related supplied literature and conceptual boundaries

| Supplied work | Relevant idea | Why it does not directly solve this problem |
|---|---|---|
| DeepEn, *Ensemble Learning for Heterogeneous Large Language Models with Deep Parallel Collaboration* | Relative anchor representations for cross-vocabulary distribution fusion | Primarily next-token autoregressive fusion; no latent masked span alignment |
| EVA, *Bridging the Gap between Different Vocabularies for LLM Ensemble* | Learned vocabulary projection using overlapping tokens | Token vocabulary alignment rather than variable-length masked region alignment |
| GAC, *Breaking the Ceiling of the LLM Community by Treating Token Generation as a Classification for Ensembling* | Union vocabulary and token-level probability fusion | Relies on a shared generated frontier |
| UniTE, *Determine-then-Ensemble: Necessity of Top-k Union for Large Language Model Ensembling* | Top-k candidate restriction and tokenizer-guided candidate expansion | AR setting; no cross-position span inference on masked canvases |
| CoRE, *Harnessing Consistency for Robust Test-Time LLM Ensemble* (arXiv:2510.13855v2) | Token/model-level consistency; robustness to misalignment | Useful motivation for gating, not a masked-span correspondence method |
| *Sampling from Your Language Model One Byte at a Time* (arXiv:2506.14123v3), §§2–3 | Shared byte space and boundary-aware prefix conditioning | Exactness results concern AR prefix sampling with tokenizer assumptions, not arbitrary internal masks |
| *Ensembling Language Models with Sequential Monte Carlo* (arXiv:2603.05432v2), §§3–5 | String-level ensemble distributions and shared byte-space inference | A global string-distribution approach; applying it to masked denoising would require a separate derivation |
| TIE, *Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models* (arXiv:2606.16281v1) | Assessing and relaying intermediate trajectories in masked diffusion | A related trajectory-level ensemble; not our proposed soft aligned span fusion |

These are conceptual connections to the supplied papers, not evidence that the proposed SA-CTCA algorithm has already been validated by them. No novelty or priority claim is made on the basis of this limited source set.

## 4. Proposed decisions (not established by the report)

| Decision | Rationale | Status |
|---|---|---|
| Two models and synchronized master-controlled schedule | User-specified research scope | Fixed assumption |
| Exact decoded text as primary match criterion | Avoid semantic substitution and make matching testable | Proposed |
| Bidirectional bounded candidate search | Cover split/merge cases in both directions | Proposed |
| Products of native marginals | Avoid additional model passes | Approximation |
| Monotonic DP with gaps | Resolve shifts and prevent conflicting matches | Proposed heuristic |
| Reward based on length-adjusted confidence | Rank different span arities | Untuned heuristic |
| Sparse tuple probability allocation and coverage-aware mixing | Avoid duplicate mass and overconfident normalization | Proposed; unvalidated |
| Master-only unmatched fallback | Avoid reintroducing unsupported positional evidence | Conservative design choice |
| Independent master top-K initially | Isolate alignment effects from sampler changes | Proposed |
| Restrict spans to legal contiguous active regions initially | Preserve anchors and block eligibility | Conservative design choice |
| Optional atomic commitment and JSD | Study joint coherence and selection reliability separately | Future ablations |

## 5. Suggested revised RQ2

> How can two heterogeneous masked diffusion language models infer variable-length lexical span correspondences across synchronized masked generation canvases while preserving native tokenization, a master-controlled commitment schedule, and a fixed decoding-step budget?

The intended distinction is not that different tokenizers require different initial mask counts. Rather, even with equal mask counts, the predicted text can have different token boundaries and correspondences. The auxiliary native sequence length may subsequently change when committed text is reconstructed.

## 6. What remains unresolved

Whether candidate spans can be decoded faithfully across uncertain tokenizer boundaries; whether products of marginals yield useful evidence early in denoising; how to score ambiguous or accidental matches; how much auxiliary mass should be trusted; how to retain joint span coherence under fixed-budget commitments; and whether any accuracy benefit outweighs latency.

The package contains research notes and conceptual pseudocode, not implementation changes. The actual source code, tokenizer outputs, runtime profile and experimental logs were not inspected. No code-level compatibility or measured improvement has been claimed. All worked numerical examples are synthetic, and the proposed equations and defaults should be treated as hypotheses for testing.
