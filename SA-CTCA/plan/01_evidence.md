# Stage 01 · Native row evidence

Working tree based on `b986c2a`. Reuse the [Stage 00 environment and tokenizer revisions](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_evidence.md). Append `/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_native.py` to the [CPU regression command](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_baseline.md) and run the frozen replay separately.

## Stage 02 input contract

Call `_forward_native_rows` in [CTCATSESampler](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca_sampler.py) with the current block and the per-example run caches. The [native data structures](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/native.py) describe one batch. Treat tensors as read-only. The normal sampler still runs C0 until Stage 05 wires the alignment modes.

- `master_positions` and `auxiliary_positions` contain absolute batch and sequence coordinates. Dream's logits already account for the preceding position. `regions` carries generation-relative starts and a shared packed row slice. Never span two regions.
- `master_candidates` and `auxiliary_candidates` contain up to **32 lexical IDs per mask** with their original native probabilities, descending by probability with lower ID first on ties. Skip padded entries (ID −1, mass 0). Use these lists for seed and beam expansion. `SpanSearchConfig(top_k=...)` controls the cap.
- Use the full `master` and `auxiliary` matrices for exact counterpart lookup and master fusion. The cap bounds downstream candidate work. Full native softmax and row storage still scale with vocabulary size.
- `invalid_auxiliary_rows` identifies nonfinite auxiliary evidence. Skip spans touching these zero-support rows and report the reason. Invalid master rows, lossy reconstruction, inconsistent mappings and context overflow raise errors.

## Verification

- A · The existing loader and sampler enforce model roles and positive generation dimensions. New checks cover search settings, token limits, block totals, padded zeros, fixed versus compacted schedules and expanded native context. The strict length check takes `expected_rounds`. Legacy scheduling allows compaction.
- B · The CPU fixtures cover expansion, contraction, merging committed runs, cache replay, literal mask rejection, padding, mismatched maps, disjoint regions and block clipping. A five-token prompt followed by a mask, two committed pieces and another mask yields mask positions 5 and 8.
- C · Sentinel logits distinguish adjacent rows, examples and native conventions. Checks include filtering, temperature, top-32 tie handling, lookup beyond the seed set, finite probabilities and local auxiliary abstention.

Loaded both tokenizers offline with [get_tokenizer](/home/juan.guevara/naruto/dllm-epiplexity/dllm/utils/models.py). For each direction, encoded the text without added specials, placed it between masks, supplied a five-ID auxiliary prompt and verified the [rebuilt view](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/canvas.py) with `verify_runs=True`. All 16 directional checks preserved decoded text and both mask offsets. Inputs were ` playing`, `  return x + 1\n`, ` café!`, ` tokenizer`, ` alignment`, ` diffusion`, `12345` and `مرحبا`.

| Input | LLaDA IDs | Dream IDs |
|---|---|---|
| ` playing` | 6124 | 5619 |
| ` café!` | 67656, 0 | 51950, 0 |
| `مرحبا` | 13919, 15115, 46018, 30077, 7603 | 124122, 29825, 124671 |

The Arabic fixture exercises reconstruction beyond the proposed three-token search bound. Use the ` playing` fixture for 1:1 with these revisions. The design's 1:2 split is synthetic.

Final run passed 111/111 tests in 20.16 s, including 17 focused Stage 01 cases. All four frozen CPU traces matched exactly. Real checkpoint inference is scheduled for Stage 06.
