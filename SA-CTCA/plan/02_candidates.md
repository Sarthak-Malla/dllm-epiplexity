# 02 · Discover exact span matches

**Complete** — [Stage 02 evidence](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/02_evidence.md)

**Entry** — Paired native rows from Stage 01 or equivalent toy fixtures. **Output** — Candidate edges with per-side token tuples and log scores.

- [x] Implement a model-independent search helper under [CTCA](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca). Start with same-start 1:1 exact matches. Expand each side's top-k seeds by encoding their text with the other tokenizer. Gather counterpart scores from full native rows, including pieces outside the counterpart's top-k.
- [x] Add bounded multi-token beams on both sides for every legal start and length through L. Extend in log space, cap expansion, break ties deterministically and join by verified decoded bytes within the band. Cache tokenizer proposals only with revision-aware keys. Revalidate context and legality on every use.
- [x] Verify lossless decoding across known boundaries, preserving case, spaces, indentation, punctuation and Unicode. Reject uncertain byte fragments, empty strings and lexical use of mask, pad or EOS. Keep termination handling with the sampler. Reject crossings of anchors, prompts, padding, active blocks and generation limits.
- [x] Group by example, region and `(master_start, auxiliary_start, r, s)`, then by decoded bytes. Store unique token-ID tuples separately per side and their sums of native log probabilities. A reverse discovery of the same tuple adds no mass. Distinct segmentations of one string remain available. Avoid materializing a Cartesian join of aliases.
- [x] Test every arity through 3:3, both one-sided discoveries, alias collisions, invalid boundaries, cache invalidation and search pruning. Compare unpruned toy search against enumeration and log recall under production bounds. Use [worked examples](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/04_worked_examples.md) as synthetic fixtures. Discover actual tokenizer splits independently.

**Exit** — [D–E](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/09_full_design_test_spec.md) pass. Save small edge sets for the shifted, repeated-text, many-to-many and all-gap cases. Continue to [alignment](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/03_alignment.md).
