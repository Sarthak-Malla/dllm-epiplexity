# Span-Aware Cross-Tokenizer Canvas Alignment (SA-CTCA)

**Research design notes · 18 December 2026**  
**Scope:** two heterogeneous masked diffusion language models, one master and one auxiliary.  
**Status:** proposed extension to the current CTCA implementation; not implemented, tested or established as an exact probabilistic method.

## Start here

Our current CTCA shares a logical masked canvas between models. It can rebuild the auxiliary view from the master's committed text while maintaining an equal number of unresolved masks. However, an equal mask count does not imply that the two models' predictions at the same logical index refer to the same part of a potential sentence.

SA-CTCA proposes to align short, provisional token sequences that decode to the same text. It uses a bounded, bidirectional candidate search, a monotonic alignment with gaps, and approximate span probability fusion. It then projects the result back to the master's token positions so that the existing sampler can still commit exactly the scheduled number of tokens.

```text
Master state -> reconstruct auxiliary view -> two model forward passes
     -> native probabilities at corresponding masks
     -> bidirectional span candidate search
     -> exact decoded-text matching + monotonic alignment
     -> coverage-aware span fusion -> master token marginals
     -> existing top-K commitment -> next master state
```

The proposed method changes how evidence is aligned and fused, not who controls decoding. The auxiliary never independently commits tokens.

## Reading order

| File | Contents |
|---|---|
| [01_problem_and_current_ctca.md](01_problem_and_current_ctca.md) | Problem statement, current report, invariants and what remains unresolved. |
| [02_algorithm.md](02_algorithm.md) | End-to-end algorithm and all alignment types, with candidate generation and DP. |
| [03_probability_fusion.md](03_probability_fusion.md) | Equations, coverage, sparse marginalization and consensus gating. |
| [04_worked_examples.md](04_worked_examples.md) | Numerical examples in both directions, many-to-many, gaps and a complete decoding trace. |
| [05_implementation_notes.md](05_implementation_notes.md) | Minimal conceptual integration guide, pseudocode and performance considerations. |
| [06_caveats_and_failure_modes.md](06_caveats_and_failure_modes.md) | Assumptions, biases, edge cases and theoretical limitations. |
| [07_evaluation_and_tests.md](07_evaluation_and_tests.md) | Staged ablations, unit tests, alignment diagnostics and empirical evaluation. |
| [08_sources_and_design_decisions.md](08_sources_and_design_decisions.md) | Source provenance, current evidence, proposed decisions and unresolved questions. |
| [09_full_design_test_spec.md](09_full_design_test_spec.md) | Detailed per-stage acceptance tests, numerical oracles, integration checks and release gates. |

## Design in one sentence

Use text equivalence to match **variable-length hypothetical spans** on the two native prediction grids, then transfer only bounded, aligned evidence into the master canvas without altering the mask budget.

## Suggested first implementation

Start with exact decoded-text matches, `k=10`, maximum span length `L=3`, a small beam and a narrow search band. Use a single best monotonic alignment, coverage-aware convex fusion and the existing independent top-K master commitment policy. Treat these parameter values as starting points, not recommendations established by experiments. Keep current CTCA available as a separate baseline and use master-only predictions for unmatched regions in the first SA-CTCA variant.

The key scientific distinction: a span may be representable by either tokenizer, but its probability and location are still inferred from noisy marginal predictions. No guarantee of exact linguistic alignment or improved task accuracy is claimed.

## How to use these notes

The files are standalone Markdown and can be added to a repository or read locally. Equations use Markdown LaTeX and diagrams use plain text. The implementation guide intentionally avoids assumptions about file names, classes, APIs or the codebase structure. Only the updated research report and the design discussion were available; the repository itself was not inspected.
