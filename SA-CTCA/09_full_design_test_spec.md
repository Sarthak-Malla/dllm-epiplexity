# 09 — Full-design test specification and acceptance gates

[Home](README.md) · [Algorithm](02_algorithm.md) · [Fusion](03_probability_fusion.md) · [Examples](04_worked_examples.md) · [Evaluation](07_evaluation_and_tests.md)

**Status:** proposed acceptance specification, not a test execution report. No repository, model weights, or test runner was inspected. All checks below are unexecuted. The test IDs and fixtures are independent of the eventual code layout. The design under test is the two-model SA-CTCA primary variant: master-owned canvas, equal unresolved mask counts, bidirectional bounded exact-text span discovery, monotonic DP with gaps, coverage-aware fusion, sparse marginalization and the existing independent top-K sampler. Optional variants have their own gates.

## 0. How to use this file

- **Required:** every applicable check in A–L must pass before claiming the primary design is correctly implemented. Run synthetic tests first, then actual-tokenizer/model integration tests. Section M applies only to enabled optional variants. Section N addresses empirical research claims, not unit correctness.
- A checkbox denotes a test to implement and run, not a passing result. Record test ID, configuration, seed, fixture/model revision, observed value, expected value, runtime and pass/fail/blocked status. Blocked is not passed. A legitimately inapplicable test must have a documented reason.
- The fixtures use toy token IDs and byte strings; the illustrative `playing` splits are **not** asserted to occur in the actual LLaDA/Dream tokenizers. For real tokenizer tests, discover verified analogous splits and save token IDs and bytes in reproducible fixtures.
- Use a float64 CPU reference for tiny numerical fixtures. Suggested absolute tolerance `1e-10` (reference), `1e-6` (FP32 probability calculations); for mixed precision use FP32 accumulation and a documented, measured tolerance. Compare integer counts, masks, token IDs and exact decoded bytes exactly. Do not silently clip substantial mass errors or hide NaN/Inf with renormalization.
- For deterministic tests fix tie-breaking, seeds, temperature, model evaluation mode, and device behavior as appropriate. Compare distributions with tolerances; assert exact token choices only for unique maxima or a documented tie policy.
- A supported fallback is master-only using an otherwise valid native master row, with a recorded reason. Invalid master rows, impossible schedules or inconsistent canvas mappings should fail explicitly; they cannot be repaired by pretending fusion succeeded.

### Acceptance ladder

| Gate | Required stage | Exit condition |
|---|---|---|
| G0 | A–C: configuration, canvas and native rows | Shape/index/schedule invariants hold on synthetic and real tokenizer fixtures. |
| G1 | D–F: candidate discovery, matching and alignment | Both directions, all arities, gaps, offsets and DP oracle tests pass. |
| G2 | G–H: probability projection, fusion and marginalization | Coverage, conservation, numerical stability and reference equivalence pass. |
| G3 | I–J: selection and full decoding loop | Exact commitments, auxiliary rebuilding, no independent auxiliary writes, and model-call accounting pass. |
| G4 | K–L: integration, robustness and reproducibility | Both master assignments run; baseline isolation, resource limits and diagnostics verified. |
| G5 | M: optional extensions | Only enabled variants; each passes its own regression tests and G0–G4. |
| G6 | N: research evaluation | Matched comparisons and diagnostics complete; accuracy claims supported by observations, not assumed. |

## A. Configuration and schedule (before any model call)

| ID | Test | Fixture / expected result |
|---|---|---|
| A01 | Two-model scope | Exactly one master and one auxiliary; missing or extra models rejected for this variant. |
| A02 | Equal initial masks | Initialize `N=3`; both generation views contain exactly 3 native mask IDs, regardless of prompt token counts. |
| A03 | Equal step budget | `T=3`, schedule `[1,1,1]` in execution order; both get the same 3 scheduled prediction rounds. |
| A04 | Valid schedule | `N=5,T=3,K=[2,2,1]` accepted; negative, fractional, wrong-length or wrong-total counts rejected. |
| A05 | Block eligibility | At a step with 2 eligible masks, `K=3` is rejected or caught by schedule validation; never commit outside the active block. |
| A06 | Zero-commit steps | `N=2,K=[0,1,1]`: zero step makes no writes and retains mask count; call accounting follows the documented zero-step policy. |
| A07 | Empty completion | `N=0` returns empty generated content (or explicit unsupported-input error); no empty DP, argmax or normalization crash. |
| A08 | Invalid hyperparameters | Reject `k<1`, `L<1`, `B<1`, negative band/penalties, nonfinite parameters, and weights outside `[0,1]` or not summing to one. |
| A09 | Limits and special IDs | `k` larger than eligible vocabulary safely clamped or rejected; token IDs, mask ID, EOS and padding IDs validated per model. |
| A10 | Native context capacity | Detect prompt + retokenized generation expansion beyond either model's supported context. Fail explicitly or use a documented feasible policy; never silently truncate masks/anchors. |

## B. Master canvas and auxiliary reconstruction (every timestep)

| ID | Test | Fixture / expected result |
|---|---|---|
| B01 | Native prompts | Different chat templates and prompt lengths are allowed; master generation slots exclude prompt tokens. Each model gets its own prompt and mask ID. |
| B02 | Initial one-to-one mask correspondence | `[M,M,M]` maps to `[A,A,A]`; each unresolved master index maps to exactly one unique auxiliary native index in order. |
| B03 | Expansion of committed text | Master `[M, playing,M]` -> auxiliary `[A, play,ing,A]` in toy tokenizer. Both contain 2 masks; native generation lengths 3 and 4. |
| B04 | Contraction | Master `[play,ing,M]` -> auxiliary `[playing,A]`; both contain 1 mask; no placeholder retained for a merged committed piece. |
| B05 | Multiple disjoint runs | Master `[a,M,b,M,c]`: committed runs decode/retokenize separately; mask order and anchors preserved; no merge across a mask. |
| B06 | Adjacent runs merge after commitment | Commit the gap between two committed runs; rebuild the resulting whole run, allowing token boundaries to change; remaining mask mapping recalculated. |
| B07 | Noncontiguous commit | Commit rightmost before leftmost; generation order remains fixed, no shift of master logical IDs. |
| B08 | No text loss | Every committed run's auxiliary bytes equal the master's decoded bytes under verified context; whitespace/newline/indentation not stripped. |
| B09 | Literal mask-looking text | Ordinary decoded string resembling a mask marker must not silently become an unresolved special mask ID. Reject unsupported round-trip if necessary. |
| B10 | Native offset after expansion | With 5 auxiliary prompt tokens and `[A,play,ing,A]`, generation masks are at native indices 5 and 8 (zero-based), not 5 and 7. |
| B11 | No provisional writes | Candidate generation and alignment do not modify either actual input canvas, even when an edge consumes several hypothetical slots. |
| B12 | Idempotent rebuilding | Rebuild twice from the same master state; native IDs, offsets, mask mapping and region boundaries identical. |
| B13 | Padding/batch isolation | Differently sized prompts and auxiliary expansions in a batch: padding masked from generation/attention as appropriate, no cross-example mapping. |
| B14 | Committed anchors preserved | Every previous master commitment remains unchanged; auxiliary view inherits the latest master text rather than its own old predictions. |

## C. Native logits and probability extraction (every forward round)

| ID | Test | Fixture / expected result |
|---|---|---|
| C01 | Model-specific row convention | Synthetic logits with different unique peak IDs in adjacent rows: LLaDA and Dream adapters retrieve their documented predicted-token rows, including Dream preceding-position convention. |
| C02 | Prompt offsets | Changing native prompt length without changing toy generation logits does not change logical mask distributions. |
| C03 | Rebuilt mask offsets | After B03 expansion, final mask score comes from the correct shifted native prediction row; no stale index. |
| C04 | Native vocabulary sizes | Master and auxiliary may have different vocabulary dimensions; all IDs gathered from the correct native vocabulary. |
| C05 | Temperature and softmax | For eligible logits `[0,ln(3)]`, temperature 1 produces `[.25,.75]`; temperature 2 produces `[1/(1+sqrt(3)),sqrt(3)/(1+sqrt(3))]`. |
| C06 | Mask and invalid vocabulary exclusion | Native mask ID and unassigned/forbidden IDs receive zero selectable mass; valid remaining distribution sums to 1. Handle other special IDs under documented policy. |
| C07 | Full-row retention | A counterpart token ranked outside top-k remains scoreable by its native ID with its original probability; no top-k renormalization. |
| C08 | Finite and normalized rows | Every active row is finite, nonnegative and sums to 1; `-inf` log-prob for an excluded ID is permitted. |
| C09 | Malformed rows | All-excluded, NaN, invalid temperature or out-of-range IDs are detected. Invalid auxiliary evidence may abstain; invalid master evidence must fail. |
| C10 | Batch isolation | Give each example disjoint peak IDs; no example uses another example's logits or row indices. |

## D. Candidate construction and bidirectional discovery

Use exact byte-preserving toy decoders with legal tokenizations and known scores. Enable sufficient `k,L,B,W` and disable unnecessary pruning for positive fixtures unless a test explicitly targets pruning.

| ID | Test | Fixture / expected result |
|---|---|---|
| D01 | 1:1 exact | `[' playing']` vs `[' playing']`: candidate edge exists. |
| D02 | 1:2 master -> auxiliary | `[' playing']` vs `[' play','ing']`: discover both pieces and their actual scores. |
| D03 | 2:1 auxiliary -> master | Reverse D02; discover both master pieces, not merely the first. |
| D04 | 2:2 different segmentation | `[' play','ing']` vs `[' pla','ying']`: discover common bytes ` playing` via multi-token seeds. |
| D05 | Unequal multi-token lengths | `[' ab','c']` vs `[' a','b','c']`: discover 2:3 with `L>=3`; reverse yields 3:2. |
| D06 | All configured arities | Parameterize `r,s` from 1 through `L` using toy splits of the same nonempty string; discover legal edges for each when seeds/beam are sufficient. |
| D07 | Master-only discovery | Master seed maps to legal auxiliary pieces outside auxiliary top-k; match survives via full-row lookup. |
| D08 | Auxiliary-only discovery | Reverse D07; match survives even if master pieces are outside master top-k. |
| D09 | Both search directions find same tuple | Candidate and coverage counted once, not twice. Dedup key includes side, start, length and token IDs. |
| D10 | Distinct realizations | Different token-ID tuples decoding to same bytes remain separate realizations; identical tuples are deduplicated. |
| D11 | Same text at multiple starts | Preserve distinct candidate identities; do not merge probability mass across positions. |
| D12 | Maximum length | A 3-piece counterpart is legal for `L=3`, rejected for `L=2`. Rejection logged as a search limit, not evidence of disagreement. |
| D13 | Beam and seed bound | Candidate/expansion limits enforced; deterministic retention of best scores under fixed ties. Do not claim exhaustive recall at small beam. |
| D14 | Tiny exhaustive oracle | On a toy vocabulary with pruning disabled, enumerate legal tuples and verify full match set equals reference. If production uses canonical retokenization only, test its documented subset rather than assert full segmentation enumeration. |
| D15 | Zero and tiny probabilities | Excluded/zero-score tuples cannot yield positive evidence. Tiny finite log scores do not become invalid merely because direct products underflow. |
| D16 | Cache safety | Reuse cached tokenizer decomposition as a proposal; revalidate context/region legality. Switching tokenizer revision invalidates incompatible cache entries. |

## E. Decoded-text equality and admissibility

| ID | Test | Fixture / expected result |
|---|---|---|
| E01 | Exact bytes | ` play` + `ing` matches ` playing`; compare lossless text, not token spellings or IDs. |
| E02 | Whitespace | ` playing` vs `playing`, tabs vs spaces, LF vs CRLF: no exact edge unless the bytes actually match in context. |
| E03 | Case/punctuation | `Play` vs `play`, `x.` vs `x`: no exact match. |
| E04 | Unicode | NFC `é` vs decomposed `e` + combining accent: not equal under byte-exact policy. Split UTF-8 byte pieces may match only if the complete span decodes losslessly. |
| E05 | Invalid fragments | Reject lossy decoding/replacement-character artifacts when original bytes cannot be established; never match merely because both decoders produced `�`. |
| E06 | Context-sensitive tokens | Sentence-initial vs after-space representations and byte-level leading-space markers: round-trip verified in relevant context or candidate rejected. |
| E07 | Empty and special strings | Empty spans, padding, mask and ordinary-text EOS candidates rejected as lexical matches; no fake zero-length edge. |
| E08 | Committed anchor boundary | A candidate spanning `[MASK, committed, MASK]` is illegal; cannot treat compressed mask list as contiguous native text. |
| E09 | Active-block boundary | In primary conservative policy, candidate consuming slots across ineligible block boundary is rejected on both sides; document if later variant allows lookahead. |
| E10 | Generation bounds | No span may extend before generation start or beyond final available slot. |
| E11 | Region pairing | No alignment between masks in different regions separated by committed anchors, even if bytes happen to match. |
| E12 | No semantic substitution | `car` vs `automobile` is not an exact edge; optional embedding fallback must be separately labeled. |
| E13 | Edge grouping | All valid tuple pairs for the same `(master_start,aux_start,r,s)` grouped into one edge; distinct lengths/starts never pooled for coverage. |
| E14 | Round-trip vs raw spelling | Same vocabulary string with differing decoded bytes rejected; different vocabulary spellings with identical verified bytes accepted. |

## F. Positional alignment and dynamic programming

Use the reward defined in [02_algorithm.md](02_algorithm.md), or explicitly declare a different reward variant and regenerate its oracle expectations. For the deterministic fixtures set `tau=.5`, `eta=gamma_m=gamma_a=0` unless specified.

| ID | Test | Fixture / expected result |
|---|---|---|
| F01 | Identity path | Three unambiguous positive 1:1 edges at equal indices; selects all three, endpoint `(3,3)`. |
| F02 | Original example | Master `am,playing,outside`, auxiliary `am,play,ing`; sole positive matches `am` and `playing`. Path `(0,0)->(1,1)->(2,3)->(3,3)`. Master third slot is a gap. |
| F03 | Reverse direction | Master `am,play,ing`, auxiliary `am,playing,outside`; path `(0,0)->(1,1)->(3,2)->(3,3)`; auxiliary third slot is a gap. |
| F04 | Shifted later match | Master `am,playing,today,outside` vs auxiliary `am,play,ing,today`; selects `today` master 3 vs auxiliary 4, then master gap. |
| F05 | Many-to-many edge | A legal 2:3 edge followed by a 1:0 gap can reach `(3,3)`; no forced same-index alignment. |
| F06 | Crossing edges | Candidate pairs `(m1,a2)` and `(m2,a1)` cannot coexist in a monotonic path. |
| F07 | Overlapping edges | `m2<->a2,a3` and `m3<->a3` cannot coexist; each slot consumed at most once by matched edges. |
| F08 | Global vs greedy | Construct rewards: 2:2 edge reward 3, two consecutive 1:1 edges reward 2 each. DP selects total 4, not greedy 3. Test solver with injected edge weights. |
| F09 | All unmatched | No admissible edges: valid gap-only path to endpoint, score 0 at zero gap penalties, no auxiliary fusion. |
| F10 | Threshold | `C*<tau` edge rejected; at equality use explicit deterministic policy; negative reward can be skipped with free gaps. |
| F11 | Correct reward formula | For `q_m=.65,r=1,q_a=.72,s=2`, `C=sqrt(.65*sqrt(.72))`; `R=3*(C-.5)` for zero penalties. Test length and shift penalties separately. |
| F12 | Edge reward vs mass | Changing length-adjusted ranking may change selected path but never changes stored raw tuple products for a fixed edge. |
| F13 | Repeated text and ties | Multiple equal-score paths with repeated `a` or punctuation: same path under documented tie rule; ambiguity not misreported as unique certainty. |
| F14 | Band restriction | A shift of 2 is reachable for `W>=2`, unavailable for `W=1`; do not fabricate a match. When band disallows any complete path, explicit gap/master-only fallback. |
| F15 | Gap penalties | Inject a small edge graph with positive gap costs; result equals hand-computed or enumerated score including both gap types. |
| F16 | DP initialization and bounds | Only `(0,0)` initially reachable; no negative indexing, invalid backward moves or impossible states used. |
| F17 | Exhaustive path oracle | Enumerate all monotonic legal paths on grids up to 4x4 with randomized small edge weights; DP optimum equals exhaustive maximum, traceback score equals optimum. |
| F18 | Traceback invariants | Starts `(0,0)`, ends `(n,h)`, steps legal, all slots consumed once by match or gap, no overlap; all matched edges drawn from admitted edge set. |
| F19 | Region isolation | Solve two regions separated by anchor independently; concatenated edges cannot cross anchor. |
| F20 | Stale path | Change the mask pattern and native rows at next timestep; path and edge probabilities recalculated, not reused as commitments. |

### F02 numerical oracle

With `p_m(am)=.90`, `p_a(am)=.95`, `p_m(playing)=.65`, `p_a(play)=.80`, `p_a(ing)=.90`, the optimum is

```
2*(sqrt(.90*.95)-.5) + 3*(sqrt(.65*sqrt(.80*.90))-.5)
```

Use the expression rather than rounding intermediate rewards. Assert the path only when other competing admissible edges are excluded or demonstrably lower-scoring.

## G. Span scoring, coverage and auxiliary projection

For each selected fixed-length edge, use the exact construction in [03_probability_fusion.md](03_probability_fusion.md). All masses below are surrogate probabilities, not exact joint probabilities from the dLLM.

| ID | Test | Fixture / expected result |
|---|---|---|
| G01 | Raw product | `.80 × .90 = .72`; do not use the geometric mean `.848528...` as probability mass. |
| G02 | Fixed-length normalization | Enumerate the full toy Cartesian tuple space; products sum to 1 when each native row sums to 1. |
| G03 | Log-domain equivalence | Log-product and direct product agree on representable toy values; log-sum-exp agrees with explicit sums. |
| G04 | Long/tiny products | For probabilities `1e-30` at three positions, log score remains finite; if conversion to deployed dtype loses mass, record conservative abstention or use a stable higher-precision calculation. |
| G05 | Matched set only | For Example 1, `Z_m=1`, `Z_a=.90`; auxiliary unmatched `.10` is not treated as matched coverage. |
| G06 | Coverage bounds | Randomized normalized rows and deduplicated subsets: `0<=Z_m,Z_a<=1` within tolerance; material violations fail. |
| G07 | Duplicate search hits | Discover the same tuple via both seed directions ten times; `Z_m`, `Z_a` and projection unchanged. |
| G08 | Multiple auxiliary realizations | Two distinct auxiliary tuples spelling the same string with masses `.20,.30` yield text mass `.50`, not `.20`, `.30` or `1.0`. |
| G09 | Multiple master realizations | For master tuple masses `.20,.10` of the same string and auxiliary matched mass `.60`, `Z_m=.30,Z_a=.60`; projected tuple weights `2/3,1/3`. |
| G10 | Many-to-many duplicate joins | Master has 2 realizations with masses `.20,.10`, auxiliary 2 with `.20,.30`, all same decoded bytes. Four pair records must yield coverage `.30,.50`, not `.60,1.00`. |
| G11 | Allocate once across master tuples | For text `c`, sum projected weights of its master realizations equals `Q_a(c)/Z_a`; no copying full auxiliary mass to each master tuple. |
| G12 | Fixed start and length | A token event shared by two edges with different lengths/starts remains separate. Never add their coverage as if events were mutually exclusive. |
| G13 | Zero auxiliary coverage | `Z_a=0`: no normalization by zero, effective auxiliary weight 0, original master row retained. |
| G14 | Zero master coverage | `Z_m=0` or `Q_m(c)=0` for required allocation: reject edge or remove invalid text group under explicit policy, recompute coverage; never divide by zero. |
| G15 | No candidate matches | No sparse distribution created; master-only output. |
| G16 | Invalid coverage | Inject `NaN`, negative mass or `Z>1+tol`; test detects failure/abstention and logs reason. |
| G17 | Projected support and mass | Projection has only legal master tuples of the selected fixed length, finite nonnegative weights summing to 1. |
| G18 | Permutation invariance | Reorder candidate discovery and grouping; projected distribution unchanged within tolerance. |
| G19 | Sparse projection oracle | Enumerate a toy fixed-length master space, aggregate exact decoded-string groups and allocate proportionally; sparse implementation agrees tuple by tuple. |

## H. Fusion and marginalization

Primary rule: `lambda = w_a * g * min(Z_m,Z_a)`; use `g=1` for accepted edges and 0 for rejected edges in the initial variant. Normalize the projected auxiliary distribution within the matched set only, not the full master distribution over unmatched alternatives.

| ID | Test | Fixture / expected result |
|---|---|---|
| H01 | Numerical 1:2 fixture | Example 1: master `[.65,.25,.10]`, auxiliary normalized `[.80,.15,.05]`, `lambda=.45`; fused `[.7175,.2050,.0775]`. |
| H02 | Numerical 2:1 fixture | Example 2: `lambda=.49`; fused tuple masses `[.6857,.2143,.0898,.0102]`; first row `[.7755,.2245]`, second `[.90,.10]`. |
| H03 | Numerical 2:2 fixture | Example 3: `q_m=.72,q_a=.8075`; sole matched tuple, `lambda=.36`; fused tuple mass `.8208`, all other mass `.1792`. |
| H04 | Both master pieces influenced | Master first row `[play:.6,walk:.4]`, second `[ing:.6,ed:.4]`; auxiliary `playing:.9,walked:.1`. `Z_m=.52,Z_a=1,lambda=.26`; both selected master-piece probabilities become `.678` (`.74*.6+.26*.9`). |
| H05 | Weight endpoints | `w_a=0` or `g=0` => exact master-only rows; `w_a=g=Z_m=Z_a=1` => projected auxiliary marginals. |
| H06 | Identical distributions | Same-token 1:1 full coverage, equal native rows: fusion unchanged for every weight. |
| H07 | Low coverage | `w_a=.5,g=1,Z_m=.01,Z_a=.9` gives `lambda=.005`; no large auxiliary injection from a tiny master matched subset. |
| H08 | Unmatched slot | F02: master `outside` row unchanged, even though auxiliary final slot was used in the previous edge. |
| H09 | Unmatched tuple mass | Example 2: `walk+ed` retains `.51*.02=.0102` under primary rule, not `.02` and not zero. Do not confuse unmatched tuple with unmatched slot. |
| H10 | No duplicate fusion | Instrument row updates: at most one selected span update per master slot; no legacy CTCA injection into the same fused row. |
| H11 | Normalization and bounds | Every fused row finite, nonnegative, normalized, with no probability on forbidden master IDs. |
| H12 | Sparse marginal reference | Explicitly form the toy joint mixture and sum over all other dimensions; each row equals sparse mixture of native row and projected auxiliary marginal. |
| H13 | Marginal scatter-add | Tuples `(A,X):.40,(B,Y):.35,(C,Y):.25`: projected marginals `[A:.40,B:.35,C:.25]` and `[X:.40,Y:.60]`. Contributions to `Y` summed. |
| H14 | Joint coherence limitation | Same H13 fixture has independent argmax `(A,Y)` absent in joint support. Primary sampler may produce it; test must expose and log this limitation, not impose an atomic guarantee. |
| H15 | Convex-mixture property | For any row entry, fused value lies between native master and projected auxiliary values; total variation from master <= `lambda`. |
| H16 | Batch and region isolation | Multiple selected edges across examples and regions update only their own assigned master rows; committed and ineligible rows untouched. |
| H17 | Numerical extremes | Random sparse weights, near-one/near-zero masses, low precision inputs: stable FP32-or-higher accumulation, no invalid normalized rows. |
| H18 | Master-only fallback | Any rejected/invalid auxiliary edge leaves valid master probabilities unchanged and logs reason; no stale projected weights. |
| H19 | No dense joint allocation | Verify sparse implementation does not allocate a `|V_m|^r` tensor for normal runs; tiny oracle allocation allowed only in tests. |

## I. Selection, commitment and budget enforcement

| ID | Test | Fixture / expected result |
|---|---|---|
| I01 | Confidence definition | Native fused row `[.2,.8]` gets `S=.8` under primary rule. No unannounced span-reward substitution. |
| I02 | Top-K exact | Four eligible masks with confidences `[.8,.3,.9,.7]`, `K=2`: commit positions 3 and 1 with their fused argmax IDs (one-based fixture). |
| I03 | Out-of-order commitment | Highest-confidence mask is not leftmost; commit it, not a prefix. |
| I04 | Committed/blocked exclusions | A committed or inactive slot with score `.99` cannot enter top-K; choose among eligible masks only. |
| I05 | Tie behavior | Equal confidence at K boundary; choose via documented deterministic tie rule, exactly K slots. Token-ID ties likewise deterministic in greedy mode. |
| I06 | One master, many auxiliary | Commit a selected 1:2 match: exactly one master mask resolves. Auxiliary native committed text may expand, but unresolved count drops only by one. |
| I07 | Many master, one auxiliary | With `K=1`, a 2:1 match may commit only one master piece under primary rule; no forced second commitment. |
| I08 | No overwrites | Previous committed tokens, prompt and padding remain unchanged. Only selected unresolved master slots change. |
| I09 | No auxiliary commitments | Selected auxiliary spans are metadata only; no independent auxiliary argmax writes, no permanent consumption of auxiliary mask indices. |
| I10 | Exact per-step mask count | If remaining master masks `R_t`, then after scheduled `K_t`, `R_next=R_t-K_t`. Rebuilt auxiliary view has same `R_next`. |
| I11 | End of block | No eligible masks left in completed block; next block activates under baseline schedule. No accidental jump or cross-block commits. |
| I12 | Zero K / last step | `K=0` writes none; `K=R_t` commits all legal remaining masks. No off-by-one or empty selection failure. |
| I13 | EOS policy | Reproduce documented baseline EOS/special-token behavior. If strict fixed mask schedule continues after EOS, it must still count correctly; if early stop enabled, report it as a separate schedule policy and account for both model budgets. |
| I14 | Greedy vs stochastic | Initial greedy fixture uses unique argmax. If sampling is enabled, validate selectable support, reproducible seed and exact K; do not require greedy outputs. |

## J. End-to-end synthetic decoding loop

Use stub forward passes with known probability rows, toy tokenizer fixtures and a commitment oracle. These tests exercise the actual connected pipeline rather than testing isolated helpers only. For the numerical trace, constrain supplied probabilities/eligible slots so the specified commitment is the unique winner; do not assume alignment guarantees that order on arbitrary distributions.

### J01. Complete three-step trace (required)

| State | Actual master canvas | Rebuilt auxiliary canvas | Remaining masks each |
|---|---|---|---:|
| Initial | `[M,M,M]` | `[A,A,A]` | 3 |
| Commit slot 2, ` playing` | `[M, playing,M]` | `[A, play,ing,A]` | 2 |
| Commit slot 1, ` am` | `[ am, playing,M]` | `[ am, play,ing,A]` | 1 |
| Commit slot 3, ` outside` | `[ am, playing, outside]` | `[ am, play,ing, outside]` if rebuilt | 0 |

Assertions at every row: exact counts, preserved master slots, legal auxiliary native mask indices, committed text equivalence, no extra writes. At initial prediction round, inject competing provisional hypotheses from Example 4 and ensure the 1:2 match consumes auxiliary slot 3 only as hypothetical evidence; the master third slot remains unmatched. Recompute alignment on every new state. Final output decoded by master tokenizer is ` am playing outside`. For `T=3,K=[1,1,1]` and no early stopping, exactly 3 generation forward calls per model per example (or 3 rounds in batched execution), 6 total across models. A final auxiliary reconstruction is optional if not needed for generation; it must not trigger an unbudgeted forward pass.

| ID | Test | Fixture / expected result |
|---|---|---|
| J02 | Reverse complete trace | Swap split/merged toy tokenizers, exercise 2:1, partial commit then reconstruction; preserve count and output master text. |
| J03 | Multi-region trace | Commit interior anchors first, then fill disjoint runs; no alignment crosses committed text. |
| J04 | Shift trace | Example 5: off-index `today` match updates correct master row, unmatched `outside` remains native master; following timestep recomputes correspondence. |
| J05 | No-match trace | All auxiliary text incompatible for every step: exact same master trajectory as native-only reference given identical master inputs, schedule, weights effectively zero and deterministic sampling. |
| J06 | Mixed arities | Single region has 1:1, 1:2, 2:1, 2:2 plus gaps; nonoverlap, both endpoint counts and correct sparse updates verified. |
| J07 | Multi-commit schedule | `N=5,T=3,K=[2,2,1]`: mask counts `[5,3,1,0]` for both; total commitments 5. |
| J08 | Active blocks | Multiple blocks, match candidates adjacent to boundaries; schedule remains identical to configured reference. |
| J09 | Auxiliary abstention | Inject invalid auxiliary row/zero coverage at one round; valid master-only fallback, schedule completes, subsequent round recovers normally. |
| J10 | No unbudgeted model calls | Count actual forward invocations with candidate search, DP, fusion, JSD disabled: no re-scoring forward passes; distinguish rounds, batching and extra evaluation calls. |
| J11 | State immutability | Snapshot pre-step state; only actual commit writes modify master; candidate lists and alignment paths cannot mutate it. |
| J12 | Randomized loop properties | Generate valid small schedules, random legal toy tokenizations and logits; assert normalization, nonoverlap, exact counts, no forbidden outputs and final completion for each step. |
| J13 | Final decoding | Decode only the master output generation span using its tokenizer; no prompt leakage, auxiliary fragments or unresolved masks in strict full-completion mode. |
| J14 | Deterministic replay | Repeat toy run with identical configuration and seeds; identical path, commitment trace and output. |

## K. Real-model integration and baseline regression

These checks require access to the actual code and the exact checkpoint/tokenizer revisions. They are deliberately interface-level tests; no function/class names are assumed.

| ID | Test | Expected result |
|---|---|---|
| K01 | Actual tokenizer fixture inventory | Record LLaDA and Dream revisions, vocab sizes, special IDs, and verified native token/byte examples of 1:1, 1:many, many:1, many:many where available. Missing fixture types documented, not fabricated. |
| K02 | Actual tokenizer context | Verify whitespace, punctuation, code indentation, Unicode and boundary round-trips in both directions, including actual committed-run reconstruction. |
| K03 | Actual logit convention | Verify each model adapter's position convention against actual model behavior and a sentinel-row test; especially Dream preceding-position logits and changed auxiliary offsets. |
| K04 | LLaDA master / Dream auxiliary | Small full-generation smoke run passes every per-step invariant, no invalid row or index. |
| K05 | Dream master / LLaDA auxiliary | Same checks with roles swapped. Bidirectional proposal discovery does not imply identical final outputs across master assignments. |
| K06 | Existing CTCA regression | New feature disabled: old CTCA configuration reproduces recorded deterministic baseline traces/scores within documented tolerance, with no new alignment path executed. |
| K07 | Master-only regression | `w_a=0` yields identical master output and commitment trajectory to an otherwise identical native-only run; account for any configured differences in special-token filtering or sampling before claiming equivalence. |
| K08 | Identical tokenizer control | Feed identical aligned native distributions and enable only exact 1:1 identity matches; reproduces ordinary probability mixture at full coverage. In bounded search with partial coverage, compare against expected coverage-aware rule instead. |
| K09 | Batch consistency | Compare single-example inference to batched inference with same prompt/configuration; rows agree within tolerance, unique deterministic choices preserved. |
| K10 | Real context expansion | Stress auxiliary native length using committed runs that expand under its tokenizer; mapping remains valid and length limit detected. |
| K11 | Actual task prompts | Smoke tests on arithmetic, code, and reasoning prompts, including long code indentation and EOS handling. No malformed final outputs caused by implementation errors. Task correctness itself measured in N. |
| K12 | Integration invariants enabled | Debug assertions run on a real-model subset at every timestep: valid rows, legal selected edges, mask counts, budget, no overlap and no stale native indices. |

## L. Resource, diagnostics and fault-handling tests

| ID | Test | Expected result |
|---|---|---|
| L01 | Search bounds | Sweep `k,L,B,W`; retained candidates, expansions and DP states respect documented limits; no accidental exhaustive production path. |
| L02 | Long masked region | Exercise configured lengths 256, 512, 768 on synthetic rows or real subset; record CPU/GPU time and memory; no runaway allocation or timeout under a predeclared test budget. |
| L03 | Many short regions | Same total masks split by many anchors; performance and indexing stay valid; no quadratic full-canvas search if implementation claims region-local complexity. |
| L04 | High collision strings | Repeated text and many matching tuples do not create unbounded pair joins; dedup and limits effective. |
| L05 | Cache lifetime | Static tokenizer proposals reused safely, per-step probabilities and mask-dependent legality not cached incorrectly; bounded cache growth. |
| L06 | Device/dtype | Native probability tensors and sparse updates on expected device and dtype; no invalid device-index mix, unnecessary dense copies or precision regressions. |
| L07 | Call budget and latency | Log forward rounds per model, native sequence lengths, total wall time, alignment time, peak allocated memory and throughput; compare to current CTCA. Equal forward counts must not be reported as equal FLOPs or latency. |
| L08 | Diagnostic accounting | Matched master/aux slot counts equal sums of edge lengths; gap counts close region totals; coverage, effective weights and rejection reasons consistent with actual path. |
| L09 | Low-coverage and gap logs | Rejection/no-match cases distinguish search pruning, byte mismatch, no valid span, threshold, band, zero mass and malformed state. No false assertion of linguistic opposition. |
| L10 | Decision-change logs | Record master-only vs fused argmax/selection on same state; verify diagnostics against known toy changed and unchanged rows. |
| L11 | No silent exception fallback | Inject each documented failure; explicit error or logged valid master-only fallback. Invalid master state must not be silently accepted. |
| L12 | Reproducible artifacts | Persist configuration, model/tokenizer revisions, schedule, seeds, dataset/evaluator version and test outcomes. Distinguish deterministic replay from statistical reproducibility. |
| L13 | Performance gate | Predeclare acceptable memory and latency limits for target hardware before benchmark. Failure blocks deployment/efficiency claims, not necessarily mathematical correctness. No numerical limit invented without hardware measurements. |

## M. Optional extensions — conditional acceptance tests

These are **not required to pass for the primary design with the options disabled**. If enabled, all applicable tests below and G0–G4 must pass. Each option should be a separately identifiable configuration. Do not claim that an optional method is implemented simply because its equations are documented.

### M1. Aligned Jensen–Shannon consensus gating

| ID | Test | Expected result |
|---|---|---|
| M101 | Correct comparison | Compare native master and projected auxiliary marginals on the same master vocabulary; never raw mismatched native indices. |
| M102 | Equal rows | JSD=0; confidence unchanged. |
| M103 | Disjoint support | `p_m=(1,0),p_a=(0,1),lambda=.5`: JSD=`ln(2)`, agreement factor 0, gated score 0. |
| M104 | Unequal weight | Same rows with `lambda=.2`: JSD=`-.8 ln(.8)-.2 ln(.2)`; factor `1-JSD/ln(2)` lies in `[0,1]`. |
| M105 | Weight zero / unmatched | Use master-only score; no NaN from absent auxiliary distribution. |
| M106 | Entropy zero convention | `0 log 0=0`; random normalized rows yield JSD >=0 and <= binary weight entropy <=`ln(2)` within tolerance. |
| M107 | Exact budget under gating | Scores may all be zero; still commit exactly K eligible slots using tie policy. Do not stall or accelerate schedule. |
| M108 | Aligned vs raw disagreement | `playing` vs `play+ing` with high aligned evidence: verify no raw auxiliary `ing` vs master `outside` comparison for the unmatched slot. |

### M2. Matched-mass-preserving fusion alternative

| ID | Test | Expected result |
|---|---|---|
| M201 | Matched set conservation | With matched native master mass `Z_m`, fused matched mass remains exactly `Z_m`. |
| M202 | Unmatched tuple preservation | Example 2 unmatched tuple `walk+ed` remains `.02`, unlike `.0102` under primary mixture. |
| M203 | Sparse marginal oracle | Subtract redistributed matched mass from original marginals and add projected mass; equals explicit joint construction. |
| M204 | Endpoints | `beta=0` yields native master; `beta=1` replaces matched distribution only, not unmatched tuples. |
| M205 | No mixed formulas | Only selected fusion variant runs; normalization, bounds and row coverage logged under corresponding rule. |

### M3. Adaptive weights and alignment confidence

| ID | Test | Expected result |
|---|---|---|
| M301 | Model weight normalization | Nonnegative finite weights sum to 1 each step; equal evidence gives equal weights under symmetric rule. |
| M302 | Entropy/margin degeneracies | All margins zero, all scores equal, missing evidence: documented finite fallback, no `0/0`. |
| M303 | Reliability bounds | `g` finite in `[0,1]`; endpoints behave as expected, increasing `g` with fixed other inputs increases auxiliary weight. |
| M304 | Alternative-path ambiguity | If path margins used, tied paths yield low/ambiguous reliability under defined mapping, not false certainty; oracle verifies path scores. |
| M305 | Calibration claims | Use held-out analysis of confidence versus actual correctness before calling `g` a calibrated probability; test monotonicity and calibration separately. |

### M4. Legacy CTCA / relative-anchor fallback

| ID | Test | Expected result |
|---|---|---|
| M401 | Routing precedence | Valid exact span match takes precedence; fallback only where configured and no double injection. |
| M402 | Fallback row validity | Cached anchor transport produces nonnegative normalized legal master rows; invalid/zero mass abstains or errors under explicit policy. |
| M403 | Block and span constraints | No fallback first-piece projection across forbidden positions; document any cross-block policy difference. |
| M404 | Gap semantics | Hybrid fallback logs its use as approximate evidence, not exact positional correspondence. |
| M405 | Disable regression | Turning hybrid fallback off restores primary exact-only unmatched behavior. |

### M5. Atomic master span commitment

| ID | Test | Expected result |
|---|---|---|
| M501 | Group cost | Cost equals count of master slots, not auxiliary pieces; 1:2 costs 1, 2:1 costs 2. |
| M502 | Budget too small | With K=1, a 2-token atomic group cannot be selected; legal singleton fallback fills budget. |
| M503 | Nonoverlap | Groups sharing a master slot cannot both be selected; no duplicate cost. |
| M504 | Exact budget | For K=3 and groups of sizes 2,2,1, choose valid disjoint combination costing exactly 3 or singleton fallback. |
| M505 | Joint coherence | H13 fixture: selected atomic tuple belongs to supported group candidates, not unsupported independent marginal argmax `(A,Y)`. |
| M506 | Group objective oracle | On tiny groups, enumerate all feasible selections of exact total cost; exact solver agrees with maximum utility. If greedy is chosen, report approximation and test feasibility, not optimality. |
| M507 | Eligibility and no deferred debt | Cannot consume committed, out-of-block or future-budget slots; no reservation that changes later K. |
| M508 | Rebuild after group | All chosen master pieces committed together, auxiliary reconstructed from new runs; same remaining mask count on both sides. |

### M6. Broader search / multiple alignments / extra conditional model calls

Only if implemented: define the variant's mathematical contract before testing. For multiple alignment paths, require normalized path weights (tiny exhaustive oracle), no duplicate event counting, and valid master marginals after path averaging. For conditional rescoring, test conditioning order, preservation of actual canvas and exact additional call accounting; do not claim primary-budget equivalence. For cross-block lookahead, test that evidence may be read only where permitted while actual commitments remain restricted to eligible slots. For exhaustive tokenizer segmentation search, compare with a tiny complete tokenizer lattice oracle, not merely canonical encodings. These extensions remain underspecified research directions in the current design, so no exact acceptance threshold is asserted for them.

## N. Research evaluation gates (after correctness tests)

| ID | Test / evidence | Acceptance requirement |
|---|---|---|
| N01 | Baseline controls | Both standalone models, current CTCA, and proposed SA-CTCA evaluated under matched local settings. Report both master assignments. |
| N02 | Staged ablations | Follow C0–C6 in [07_evaluation_and_tests.md](07_evaluation_and_tests.md); isolate discovery, positional DP, coverage gating and optional selection changes. |
| N03 | Bidirectional contribution | Compare master-to-auxiliary only, auxiliary-to-master only, and both. Report match arities and downstream effects. |
| N04 | Controlled alignment benchmark | Construct known clean text/tokenizer pairs, mask regions, and assess recovered span correspondences against observable reference spans. Clearly separate this from unconstrained generation. |
| N05 | Search recall | Tiny exhaustive oracle and bounded-search ablations over k/L/B/W; quantify missed matches and accuracy/cost effects, not claim exhaustiveness. |
| N06 | Alignment quality audit | Sample exact-match and gap decisions by stage, verify token bytes and actual context, distinguish chance lexical overlap from intended semantic correspondence. |
| N07 | Probability diagnostics | Coverage, effective weights, rejected edges, arity, shifts, decision changes and numerical failures reported; demonstrate useful multi-token/off-index evidence actually occurs. |
| N08 | Local task settings | GSM8K 256/64/16, HumanEval 768/384/768, MATH500 512/256/512 (new tokens/steps/block), as in report; preserve evaluator, prompt and batch settings or document differences. |
| N09 | Metric reproducibility | GSM8K flexible-extract EM, HumanEval pass@1, MATH500 corrected EM and Math-Verify with pinned evaluator versions; verify extraction on small known-answer fixtures. |
| N10 | Paired uncertainty | Record paired per-example outputs and correctness; report uncertainty intervals/significance appropriate to comparison. Avoid tuning on the held-out test set. |
| N11 | Compute fairness | Compare actual model calls, lengths, latency, memory and throughput; separate any extra-forward variant. Upstream results with different settings are contextual, not matched controls. |
| N12 | Negative results | If proposed system fails to beat current CTCA or standalone, report that result and examine diagnostics; do not treat task accuracy improvement as a unit test expected to pass. |
| N13 | Claim acceptance | Claim improved accuracy only when measured; claim alignment benefit only when ablations/diagnostics support it; claim exact mathematical properties only under stated surrogate assumptions. |

## O. Per-timestep debug contract (compact reference)

The following pseudocode expresses assertions, not an assumed repository interface. `eligible` refers to the current legal commitment region. `mapped_masks` excludes native prompt and padding. In real runs, instrument or reconstruct each assertion from the actual implementation.

```text
before forward:
  master_remaining == auxiliary_remaining == N - committed_so_far
  each unresolved master slot has exactly one ordered auxiliary mask mapping
  0 <= K_t <= number of eligible master masks
  committed text preserved by reconstructed auxiliary runs

after forward:
  exactly one scheduled native prediction round per model (unless documented zero-step policy)
  mask-to-logit row indices valid under each model convention
  valid native rows finite, nonnegative, normalized

before fusion:
  each accepted candidate has verified identical decoded bytes
  candidate spans fit legal contiguous regions and length bounds
  selected path monotonic; no master or auxiliary slot reused in matched edges
  selected edge coverage computed over deduplicated fixed-length tuples

before commitment:
  0 <= Z_m,Z_a,g,lambda <= 1 (within numeric tolerance)
  accepted projected auxiliary distributions sum to 1
  fused master rows finite, nonnegative, normalized, legal support
  unmatched master rows unchanged under primary variant
  no master row fused more than once

after commitment:
  count(newly_committed_master_slots) == K_t
  changed master slots subset of eligible unresolved slots
  all previous committed master slots unchanged
  master_remaining_next == master_remaining - K_t
  next reconstructed auxiliary_remaining == master_remaining_next
  hypothetical alignment not stored as actual auxiliary commitments

at termination (strict fixed-schedule mode):
  sum(K_t) == N
  master_remaining == 0
  output decoded by master tokenizer
  generation call count matches declared schedule and batching policy
```

## P. Sign-off template

| Gate | Status (not run / pass / fail / blocked) | Evidence / test report | Open issue |
|---|---|---|---|
| G0 | Not run | | |
| G1 | Not run | | |
| G2 | Not run | | |
| G3 | Not run | | |
| G4 | Not run | | |
| G5 | Not run / not enabled | | |
| G6 | Not run | | |

**Release rule:** no primary implementation correctness claim until G0–G4 pass. No optional-feature correctness claim until its G5 checks pass. No effectiveness, speedup or exact joint-probability claim on the basis of these tests alone. The primary design uses a bounded search, a hard alignment path and factorized span scores; passing all tests establishes conformance to that specification, not proof that every inferred linguistic correspondence is correct.
