# 04 — Worked examples

[Home](README.md) · [Previous](03_probability_fusion.md) · [Next: Implementation](05_implementation_notes.md)

All token splits and probabilities below are illustrative, not measured LLaDA/Dream outputs. The examples omit punctuation when it is not part of the demonstration. Probabilities are rounded where noted; leading spaces inside tokens are deliberate.

## Example 1 — One master token, two auxiliary tokens (1:2)

```text
Master slot 2:       [ playing]
Auxiliary slots 2–3: [ play] [ing]
```

Suppose the two models produce the following native distributions:

| Master slot 2 | Probability | Auxiliary slot 2 | Probability | Auxiliary slot 3 | Probability |
|---|---:|---|---:|---|---:|
| ` playing` | 0.65 | ` play` | 0.80 | `ing` | 0.90 |
| ` running` | 0.25 | ` runn` | 0.15 | `ed` | 0.06 |
| ` walking` | 0.10 | ` walk` | 0.05 | `s` | 0.04 |

The candidate search discovers three common strings at this pair of fixed-length spans:

| Decoded text | Master score | Auxiliary calculation | Auxiliary score |
|---|---:|---|---:|
| ` playing` | 0.65 | 0.80 × 0.90 | 0.720 |
| ` running` | 0.25 | 0.15 × 0.90 | 0.135 |
| ` walking` | 0.10 | 0.05 × 0.90 | 0.045 |
| Matched coverage | 1.00 | | 0.900 |

The auxiliary has 0.10 remaining surrogate mass on other two-token combinations. It is not discarded and then treated as if the search had full coverage. Normalize the three matched scores by 0.90 and reduce the mixing weight using coverage.

With $w_a=0.5$, $g=1$:

$$
\lambda=0.5\min(1,0.9)=0.45.
$$

| Decoded text | Master | Auxiliary (conditional on match) | Fused |
|---|---:|---:|---:|
| ` playing` | 0.65 | 0.80 | 0.7175 |
| ` running` | 0.25 | 0.15 | 0.2050 |
| ` walking` | 0.10 | 0.05 | 0.0775 |
| Sum | 1.00 | 1.00 | 1.0000 |

For instance, $p_f(\texttt{playing})=0.55(0.65)+0.45(0.80)=0.7175$.

If this position is selected for commitment, it costs one master mask. The next auxiliary view may represent that committed token with two pieces. No extra auxiliary masks were independently committed.

## Example 2 — Two master tokens, one auxiliary token (2:1)

Reverse the tokenization direction:

```text
Master:      [ play] [ing]
Auxiliary:   [ playing]
```

Master first slot: ` play` 0.80, ` walk` 0.20. Master second slot: `ing` 0.90, `ed` 0.10. Auxiliary single slot: ` playing` 0.65, ` walking` 0.25, ` played` 0.10.

The master product distribution and the auxiliary projected distribution are:

| Master tuple | Master product | Auxiliary mass | Fused tuple mass |
|---|---:|---:|---:|
| ` play` + `ing` | 0.72 | 0.65 | 0.6857 |
| ` walk` + `ing` | 0.18 | 0.25 | 0.2143 |
| ` play` + `ed` | 0.08 | 0.10 | 0.0898 |
| ` walk` + `ed` | 0.02 | 0.00 (unmatched) | 0.0102 |
| Sum | 1.00 | 1.00 | 1.0000 |

Here $Z_m=0.98$, $Z_a=1$, $w_a=0.5$, $g=1$, so $\lambda=0.49$.

Marginalize the joint evidence back to master rows:

| First master slot | Fused probability | Second master slot | Fused probability |
|---|---:|---|---:|
| ` play` | 0.6857 + 0.0898 = 0.7755 | `ing` | 0.6857 + 0.2143 = 0.9000 |
| ` walk` | 0.2143 + 0.0102 = 0.2245 | `ed` | 0.0898 + 0.0102 = 0.1000 |

The auxiliary can now influence both master pieces, not only the first. However, the second row happens to remain unchanged numerically in this example because both source marginals agree at 0.90. This is not guaranteed in other cases.

If only one master commitment is available, the initial sampler may commit just one piece. Atomic span commitment would instead require a budget of two to select both as a group.

## Example 3 — Many-to-many (2:2)

```text
Master:       [ play] [ing]
Auxiliary:    [ pla]  [ying]
Decoded:      " playing" on both sides
```

Suppose the two master pieces have probabilities 0.80 and 0.90, and the auxiliary pieces have probabilities 0.85 and 0.95.

$$
q_m=0.80(0.90)=0.72,\qquad q_a=0.85(0.95)=0.8075.
$$

The alignment ranking score is

$$
C=\sqrt{0.72^{1/2}\,0.8075^{1/2}}\approx0.8732.
$$

If this is the only discovered common candidate, the matched coverages are 0.72 and 0.8075. The normalized auxiliary candidate distribution is a point mass, but the effective mixing weight is only 0.36 under the equal-weight primary rule. The fused master tuple mass for this candidate is $0.64(0.72)+0.36=0.8208$, not 1.

Other master tuples keep the scaled native product mass, totaling 0.1792. This is a demonstration of candidate coverage protection, not evidence that a single candidate always warrants such an increase.

## Example 4 — Monotonic alignment and unmatched slots

Return to the original three-slot hypotheses:

```text
Master:      [ am] [ playing] [ outside]
Auxiliary:   [ am] [ play]    [ing]

Alignment:   1:1      1:2       1:0
```

With master/auxiliary ` am` confidence 0.90/0.95, the `am` edge ranking score is $\sqrt{0.90(0.95)}\approx0.9247$. The `playing` edge score is $\sqrt{0.65\sqrt{0.72}}\approx0.7427$.

For illustration, choose $\tau=0.5$ and zero shift/gap penalties. The rewards are approximately

- ` am` (1:1): $2(0.9247-0.5)=0.8494$.
- ` playing` (1:2): $3(0.7427-0.5)=0.7281$.
- ` outside` gap: 0.

If these are the only positive admissible edges, the DP best path is

```text
D[0,0] -> D[1,1] -> D[2,3] -> D[3,3]
```

with a total reward of approximately 1.5775. Master slot 3 is unmatched and remains master-only. It would be incorrect to compare `ing` at auxiliary slot 3 against ` outside` at master slot 3 after the former is consumed by the chosen span match.

The gap indicates no *selected reliable correspondence*. It does not prove the auxiliary would support or oppose `outside` in a different conditional state.

## Example 5 — Cumulative positional shift (not just local vocabulary splitting)

```text
Master:      [ am] [ playing] [ today] [ outside]
Auxiliary:   [ am] [ play]    [ing]    [ today]
```

The desired provisional alignment is

```text
master 1     <-> auxiliary 1
master 2     <-> auxiliary 2,3
master 3     <-> auxiliary 4
master 4     <-> GAP
```

A vocabulary-only correction at slot 2 cannot fix the shifted correspondence of ` today` at slot 3. Monotonic alignment tracks the accumulated shift. A narrow alignment band can still miss longer shifts.

## Example 6 — A full decoding trace

Assume three masks, three steps, $K_t=1$ each step. We choose the following commitments for illustration; the exact order in practice depends on the fused confidence and active block.

| Step | Actual master generation canvas | Reconstructed auxiliary view | Remaining masks on each |
|---|---|---|---:|
| Initial | `[MASK] [MASK] [MASK]` | `[MASK] [MASK] [MASK]` | 3 |
| Commit ` playing` at slot 2 | `[MASK] [ playing] [MASK]` | `[MASK] [ play] [ing] [MASK]` | 2 |
| Commit ` am` at slot 1 | `[ am] [ playing] [MASK]` | `[ am] [ play] [ing] [MASK]` | 1 |
| Commit ` outside` at slot 3 | `[ am] [ playing] [ outside]` | `[ am] [ play] [ing] [ outside]` (if reconstructed) | 0 |

The actual initial canvases contain masks, not the provisional argmax text. The previous alignment is discarded after each commitment. At the next step, the auxiliary gets the changed shared context and can now predict ` outside` in its remaining final mask. Its native length grew by one; its mask count still followed the schedule.

The model is not guaranteed to produce these subsequent predictions. They are illustrative of the state transition, not an empirical trace.

## Example 7 — Duplicate tokenizations must not duplicate probability

Assume a single fixed-length master span has two distinct token-ID realizations of the same decoded text, with surrogate masses 0.20 and 0.10. The matched auxiliary string has mass 0.60, and it is the only matched auxiliary string for this edge.

Then $Z_m=0.30$, $Z_a=0.60$, and the normalized auxiliary distribution allocates $2/3$ and $1/3$ to the two master realizations, respectively. Do not give each realization auxiliary probability 1. If a candidate is discovered by both search directions, it remains one tuple, not two.

## Example 8 — Independent argmax can break span coherence

Assume a fused joint span distribution assigns 0.40 to `(A,X)`, 0.35 to `(B,Y)`, and 0.25 to `(C,Y)`. Master position 1's highest marginal is `A` (0.40); position 2's highest marginal is `Y` (0.60). Independently committing both yields `(A,Y)`, which has zero probability in this example.

This is why span fusion followed by marginalization is not equivalent to joint span sampling. It is a deliberate compromise in the first implementation. Atomic commitment or conditional follow-up scoring are separate research variants.
