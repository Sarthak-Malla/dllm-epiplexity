I think the right direction is to develop a task-agnostic fusion algorithm that operates entirely inside the diffusion sampling process. The evaluation harness should receive a single generated response, exactly as it does for a standalone model.

The 74.30% result is encouraging, but its dependence on numerical answer extraction limits its generality. I would use it as evidence that selective collaboration works and develop the underlying mechanism at the decoding level.

# 1. End-to-end evaluation pipeline

The architecture would look like this.

                 lm-evaluation-harness
                           │
              GSM8K / HumanEval / IFEval
                           │
                     Prompt x
                           │
                 Shared masked canvas
                           │
          ┌────────────────┴────────────────┐
          │                                 │
     Model A                           Model B
          │                                 │
          └────────────────┬────────────────┘
                           │
                 Fusion controller
                           │
              ┌────────────┼────────────┐
              │            │            │
           Agreement   Uncertainty   Disagreement
              │            │            │
          Accelerate   Standalone   Intervention
              │            │            │
              └────────────┼────────────┘
                           │
                    Update canvas
                           │
                    Masks remaining?
                     │           │
                    Yes          No
                     │           │
                   Repeat    Final response
                                 │
                         Standard evaluator
                                 │
                           Task metrics

The controller never receives the ground truth, task metric, expected answer or evaluation feedback.

It operates using the information available during generation.

# 2. What should the fusion controller do?

I would formulate three distinct operations.

| Operation | Purpose | When to use |
|---|---|---|
| Accelerate | Reduce inference cost | Stable predictions with strong agreement |
| Preserve | Maintain standalone capabilities | Insufficient evidence that intervention helps |
| Intervene | Recover potential reasoning errors | Meaningful disagreement with a promising alternative |

This gives us a unified framework for improving both accuracy and efficiency.

## Stage A — Agreement-based acceleration

At denoising step t, both models observe the same canvas xₜ.

\[
p_A^i = p_A(x_i\mid x_t), \qquad
p_B^i = p_B(x_i\mid x_t)
\]

Define the agreement set:

\[
\mathcal A_t =
\left\{
i\in\mathcal M_t:
\arg\max p_A^i = \arg\max p_B^i
\right\}
\]

Your original proposal would commit every position in 𝒜ₜ.

I would introduce a second condition measuring temporal stability.

𝒮ₜ = { i∈𝒜ₜ: x̂_{A,t}ⁱ = x̂_{A,t-1}ⁱ = x̂_{B,t-1}ⁱ }

This means that a token has survived both a change in model and a change in context.

We can then adaptively increase the number of commitments.

| Situation | Example commitments |
|---|---:|
| Low agreement | 4 |
| Moderate stable agreement | 6 |
| High stable agreement | 8 |
| Near-complete stable agreement | Remaining eligible tokens, experimentally |

These are initial experimental settings. Their correctness needs to be evaluated.

## Stage B — Detect when intervention is useful

This is where I think the main research contribution lies.

We previously investigated entropy, margins and JSD. We can retain all of them as observable features.

For every eligible position, construct a feature vector:

\[
z_i =
\begin{bmatrix}
H(p_A^i)\\
H(p_B^i)\\
\operatorname{JSD}(p_A^i,p_B^i)\\
\operatorname{Margin}(p_A^i)\\
\operatorname{Margin}(p_B^i)\\
\operatorname{Rank}_A(i)\\
\operatorname{Rank}_B(i)\\
\operatorname{Stability}(i)
\end{bmatrix}
\]

The controller estimates whether changing the current decoding decision would improve the eventual generation.

There are several possible actions.

aₜ∈ { standalone, accelerate, position intervention, token intervention, branch }

The advantage of this formulation is that every action has an observable counterfactual outcome during development.

## Stage C — Counterfactual generation

Suppose the models encounter a consequential disagreement.

We temporarily create two possible futures.

                   Current canvas
                         │
             ┌───────────┴───────────┐
             │                       │
       Original decision       Alternative decision
             │                       │
         B continues             B continues
             │                       │
        Complete block          Complete block
             │                       │
             └───────────┬───────────┘
                         │
                Compare consistency
                         │
                 Select one branch
                         │
                 Continue normally

The important feature of diffusion models is that we can use bidirectional context to evaluate a partially completed generation.

That gives us an opportunity to develop an internal verifier.

# 3. A task-independent verifier through remasking

Imagine two candidate blocks c₀ and c₁.

We temporarily mask a common subset of tokens R in both candidates. We then ask both models to reconstruct those tokens.

Define the reconstruction score:

\[
S_m(c)=
\frac{1}{|R|}
\sum_{i\in R}
\log p_m(c_i\mid c_{\setminus R},x)
\]

For each model, we obtain a preference between the branches.

Δ_{A}=S_{A}(c₁)-S_{A}(c₀)

Δ_{B}=S_{B}(c₁)-S_{B}(c₀)

A conservative acceptance rule would be

┌─────────────────────────────────────┐
│  Accept c₁  if  min(Δ_{A},Δ_{B})>τ  │
└─────────────────────────────────────┘

Otherwise, retain the original branch.

This is interesting because it requires neither a numerical answer extractor nor an external reward model.

### How it might work across tasks

GSM8K

An alternative intermediate calculation changes the consistency of later quantities and reasoning steps.

HumanEval

An alternative variable initialization changes the consistency of subsequent operations, return expressions and control flow.

IFEval

An alternative structural commitment changes the consistency of headings, delimiters, formatting and subsequent sentences.

Translation

An alternative lexical choice changes the grammatical and semantic consistency of surrounding tokens.

The same reconstruction mechanism applies to each task.

The limitation is that reconstruction likelihood measures internal compatibility. A mathematically incorrect solution can still be highly coherent. Establishing how strongly this score predicts correctness is a central experiment.

# 4. Would it transfer to other tasks?

There are two distinct questions here.

Architectural transfer means we can run exactly the same sampler across tasks.

Performance transfer means the sampler improves task metrics without task-specific tuning.

The proposed architecture supports the first. We still need experimental evidence for the second.

| Method | Math | Code | Instruction following | Open-ended generation |
|---|---|---|---|---|
| Probability averaging | Yes | Yes | Yes | Yes |
| Numerical answer voting | Yes | Limited | No | No |
| Agreement-based commitment | Yes | Yes | Yes | Yes |
| Temporal stability | Yes | Yes | Yes | Yes |
| Counterfactual position selection | Yes | Yes | Yes | Yes |
| Remasking verification | Yes | Yes | Yes | Yes |
| External task-specific verifier | Yes | Yes | Yes | Task dependent |

Here, “Yes” means the method is applicable. It does not imply a demonstrated performance improvement.

## Preliminary evidence from our existing experiments

We already have some encouraging evidence for selective intervention across tasks.

| Task | Standalone B | Full fusion | Selective intervention |
|---|---:|---:|---:|
| GSM8K | 70.74% | 70.58% | 74.30% |
| IFEval | 45.66% | 41.77% | 46.77% |
| HumanEval | 26.22% | 27.44% | Pending |

The IFEval result uses visible instruction constraints to decide when to accept an alternative response.

Both selective results use task-specific information from generated text. Neither establishes transfer of the proposed remasking algorithm. They motivate developing a common selection mechanism.

# 5. Making the controller learnable

We could take this considerably further.

Instead of manually choosing thresholds for entropy, disagreement or reconstruction, we could learn a small intervention policy.

For a decoding state sₜ, define the value of an action as

\[
Q(s_t,a)=
\mathbb E
\left[
R(x_0)-\lambda C
\mid s_t,a
\right]
\]

where:

- R(x₀) is the final task reward.
- C is the computational cost.
- λ controls the accuracy-efficiency trade-off.

The intervention advantage becomes

A(sₜ,a)=Q(sₜ,a)-Q(sₜ,a_{base})

We intervene when the estimated advantage is sufficiently positive.

### Training pipeline

              Development questions
                       │
             Generate base trajectory
                       │
           Sample intermediate states
                       │
       ┌───────────────┼────────────────┐
       │               │                │
   Standalone      Position swap     Token swap
       │               │                │
       └───────────────┼────────────────┘
                       │
                Finish generation
                       │
                 Evaluate reward
                       │
              Construct paired labels
                       │
             Train small controller
                       │
               Freeze controller
                       │
              Evaluate unseen tasks

The controller could be a small MLP, logistic regression model or gradient-boosted tree initially.

There is no need to retrain either diffusion model.

The particularly interesting experiment would be to train the controller entirely on mathematical reasoning and evaluate it directly on code and instruction following, without providing the task identity.

If that transfers, we would have evidence that the controller learned something about the dynamics of diffusion generation itself.

# 6. How I would structure the experiments

## Experiment 1 — Training-free, task-independent fusion

Keep the original checkpoints and generation settings.

| ID | Method | Research question |
|---|---|---|
| E0 | Standalone A | Baseline |
| E1 | Standalone B | Baseline |
| E2 | Full arithmetic fusion | Existing baseline |
| E3 | Entropy weighting | Does uncertainty weighting help? |
| E4 | Margin weighting | Does confidence separation help? |
| E5 | Commit all agreements | How much parallelism is available? |
| E6 | Commit stable agreements | Does temporal stability preserve quality? |
| E7 | Counterfactual position selection | Can models improve commit order? |
| E8 | Counterfactual token selection | Can models correct token values? |
| E9 | Remasking verification | Can models verify alternative decisions? |
| E10 | Unified controller | Can we improve accuracy and efficiency together? |

## Experiment 2 — Cross-task generalization

| Benchmark | Capability | Primary metric |
|---|---|---|
| GSM8K | Arithmetic reasoning | Exact match |
| MATH-500 | Mathematical reasoning | Answer equivalence |
| HumanEval | Code generation | Pass@1 |
| MBPP | Programming | Pass@1 |
| IFEval | Instruction adherence | Strict prompt accuracy |
| BBH | Compositional reasoning | Task-specific accuracy |

I would freeze the controller configuration before evaluating the held-out benchmarks.

## Experiment 3 — Cross-model generalization

Evaluate progressively different model pairs.

- Same checkpoint with different prompts.
- Different checkpoints from the same family.
- Different fine-tunes with complementary capabilities.
- Different model families.

The first three are compatible with the current shared-vocabulary approach when tokenizers match. Different model families may require the alignment mechanisms we explored in dllm-epiplexity.

## Experiment 4 — Compute-matched comparisons

This is essential. Additional inference computation can independently improve results.

| Method | Nominal model passes |
|---|---:|
| Standalone | 64 |
| Single counterfactual intervention | 68–72 |
| Four bounded interventions | Up to 96 |
| Full fusion | 128 |
| Two standalone generations | 128 |
| Agreement acceleration | Variable |
| Unified adaptive fusion | Variable |

We should report:

- Task accuracy.
- Paired fixes and breaks.
- Model forward evaluations.
- Sequential denoising rounds.
- Wall-clock latency.
- GPU-seconds.
- Peak memory.
- Tokens committed per forward evaluation.

The main result should be an accuracy-versus-compute Pareto frontier.

# 7. How this would integrate into our repository

I would preserve the existing evaluation harness and introduce the controller inside the TSE pipeline.

dllm/pipelines/tse/
├── eval.py
├── sampler.py
├── trace.py
├── controller.py
├── agreement.py
├── counterfactual.py
├── verification.py
└── policies/
    ├── standalone.py
    ├── arithmetic.py
    ├── adaptive.py
    └── learned.py

The intended model configuration would expose options such as:

fusion_policy="counterfactual"
base_model="b"
agreement_policy="temporal"
max_interventions=4
verification="remasking"
verification_models="both"
max_model_passes=96

Changing the benchmark would require changing only the evaluation task and its standard generation settings. The fusion algorithm would remain identical.

This is a proposed implementation interface. I have not modified the sampler yet.

———

# 8. What I think the research contribution should be

I would center the research around the following question:

> Can diffusion language models selectively collaborate during generation by estimating the counterfactual value of their decoding decisions?

There are three complementary contributions.

1. Agreement as a mechanism for acceleration. Exploit consensus to increase parallel generation.
2. Disagreement as a mechanism for exploration. Use alternative model predictions to construct targeted counterfactual trajectories.
3. Bidirectional reconstruction as a mechanism for verification. Use the native capabilities of diffusion models to evaluate competing trajectories without task-specific answer extraction.

The third is particularly interesting to me. It exploits a property that is naturally available in masked diffusion models, and it gives us a path toward an end-to-end, training-free, task-independent collaboration algorithm.

I would start with that training-free version before introducing a learned controller. It gives us a cleaner scientific question and allows us to establish whether the underlying mechanism works.


Is this not the same as the "Who should lead to decode" paper, where they introduce TIE?

Yes, there is substantial overlap with TIE. Having read the methodology, I would reconsider the research direction I proposed. In particular, the counterfactual branching and cross-model verification mechanism is much closer to their work than I initially recognized.

The paper is Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models, published in June 2026.

## 1. What TIE actually does

TIE (Trajectory-based Iterative Ensembling) operates in three recurring stages.

1. Trajectory generation. Each model independently decodes for n steps.
2. Trajectory assessment. The intermediate trajectories are scored according to their reliability.
3. Trajectory relay. The highest-scoring trajectory replaces the intermediate states of all constituent models.

The process repeats until decoding finishes.

They investigate four scoring functions:

- Token change count.
- Top-1 probability.
- Negative entropy.
- Probability margin.

Interestingly, they also address calibration differences between models through cross-model scoring. Each intermediate trajectory is evaluated by every constituent model, and their confidence scores are averaged. Sections 4.1–4.4

That is particularly relevant to our discussion.

## 2. How much does our proposal overlap?

| Component | TIE | Our previous proposal | Overlap |
|---|---|---|---|
| Independent intermediate trajectories | Yes | Yes | High |
| Periodic trajectory selection | Yes | Yes | High |
| Cross-model trajectory evaluation | Yes | Yes | High |
| Entropy and margin scoring | Yes | Yes | High |
| Temporal prediction stability | Yes | Yes | High |
| Continuing from a selected trajectory | Yes | Yes | High |
| Remasking shared contextual tokens | No | Yes | Partial |
| Single-position causal intervention | No | Yes | Low |
| Agreement-based adaptive parallelism | No | Yes | Low |
| Learning expected intervention benefit | No | Yes | Low |

The remasking verifier is a different scoring mechanism, but the overall architecture still follows a similar generate–evaluate–select cycle.

I would consider the previous proposal an extension of TIE. Changing the scoring function alone would be a relatively weak research contribution.

## 3. One important limitation of TIE

TIE explicitly reserves answer positions during generation.

They introduce an Answer: delimiter, partition the canvas into reasoning and answer positions, and postpone unmasking the answer until reasoning is complete.

For coding, they use a Python code-block delimiter and evaluate confidence over the first eight eligible masked answer positions. Appendix A.4

This is important because it introduces a structural assumption about the generation.

It becomes less straightforward to apply to:

- Open-ended generation.
- Instruction following.
- Summarization.
- Translation.
- Creative writing.
- Tasks without a distinct final-answer region.

There is an opportunity to develop a genuinely task-independent method.

## 4. Their experimental results are also relevant to us

Their LLaDA-1.5 and Dream ensemble produces the following results.

| Method | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---:|---:|---:|---:|
| LLaDA | 78.77 | 37.4 | 45.73 | 53.16 |
| Dream | 78.39 | 48.0 | 61.59 | 63.23 |
| TIE – Token stability | 83.47 | 48.6 | 54.27 | 64.17 |
| TIE – Entropy | 83.62 | 45.2 | 57.93 | 62.76 |
| TIE – Margin | 82.56 | 48.4 | 57.32 | 62.06 |

Source: TIE, Table 3.

Their HumanEval results exhibit a phenomenon similar to what we observed on IFEval. The weaker model can compromise the stronger model's capabilities even with informed trajectory selection.

That suggests a more fundamental research question remains open.

# 5. Where I would redirect our research

TIE addresses:

> Which model currently has the most reliable decoding trajectory?

I would investigate:

> Can multiple diffusion models construct a better decoding trajectory by contributing complementary decisions within the same generation?

The distinction is in the granularity of collaboration.

### TIE — Trajectory selection

Model A     [ A A A A A A A A ]
Model B     [ B B B B B B B B ]

                  Select A
                     ↓

Shared      [ A A A A A A A A ]

### Proposed direction — Compositional decoding

Model A     [ A A A A A A A A ]
Model B     [ B B B B B B B B ]

             Select individual
             compatible decisions
                     ↓

Shared      [ A B A B B A A B ]

This is also where our original probability averaging experiments become valuable. They establish that naive composition is insufficient.

The open problem is how to identify compatible and complementary decisions.

## 6. A more distinct method — Separate position expertise from token expertise

Diffusion language models make two simultaneous decisions:

 Where to decode       What to decode
 └──────┬──────┘       └─────┬──────┘
Position selection    Token selection

Both our original fusion and TIE couple these decisions in different ways.

We could explicitly separate them.

Consider two models with different capabilities.

- Model A is better at identifying which parts of a reasoning sequence should be resolved first.
- Model B is better at predicting the correct content once those dependencies are resolved.

We could allow A to determine the generation order while B provides the token values.

i^{*} = π_{A}(xₜ)

\[
v^* = \arg\max_v p_B(v\mid x_t,i^*)
\]

xₜ₋₁=xₜ[i^{*}← v^{*}]

We could even generalize this into an assignment problem where each model contributes different position-token decisions.

Our existing experiments provide motivation for this.

179 of the 242 GSM8K grade changes between standalone B and arithmetic fusion began with a change exclusively in position selection.

That gives us an empirical reason to investigate decoding order as an independently transferable capability.

## 7. Another promising direction — Agreement as a computational resource

Your original idea is actually more distinct from TIE than my subsequent branching proposal.

TIE uses confidence to select which trajectory should survive.

We could use agreement to determine how much computation is still necessary.

The central hypothesis would be:

> Agreement between independently trained diffusion models can identify positions that require fewer denoising iterations, allowing computational resources to be concentrated on unresolved dependencies.

This leads to three mechanisms:

- Consensus: commit mutually supported predictions in parallel.
- Disagreement: preserve uncertain positions for subsequent conditioning.
- Specialization: allocate difficult decisions to the model with the most relevant demonstrated capability.

The novelty would need to be checked against adaptive parallel decoding and speculative diffusion literature as well.

## 8. My revised recommendation

I would organize our research around three competing paradigms.

| Paradigm | Fundamental question | Existing method |
|---|---|---|
| Distribution fusion | What probability distribution should we sample from? | Arithmetic and geometric pooling |
| Trajectory fusion | Which intermediate generation should survive? | TIE |
| Decision-level collaboration | Which model should contribute which decoding decision, and when? | Proposed direction |

Before developing another trajectory-scoring mechanism, I would investigate whether position selection itself is a transferable model capability.

That is a much more specific research question, supported by our existing observations, and potentially distinctive to diffusion language models.

I would also make TIE a mandatory experimental baseline for any subsequent work.