---
name: dllm-research
description: Maintain the dllm-counterfactual research worktree. Use when planning or changing its diffusion decoding experiments, reconciling Slurm results, reporting progress, comparing interventions or recording findings. Scope to this study, not general dLLM questions or other worktrees.
---

# Counterfactual diffusion research

Read [project rules](/home/juan.guevara/naruto/dllm-counterfactual/AGENTS.md) and [project overview](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/README.md). Work from /home/juan.guevara/naruto/dllm-counterfactual. Follow the user's GPU restriction. Never launch, submit or allocate GPU jobs. Provide commands for the user only.

## Pick up the study

1. If present, read the local [study ledger](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/STATUS.md). Identify the active experiment and its protocol. Keep E01 smoke and first-disagreement pilot separate from the E02 quarter-sampled study.
2. Check the worktree and run `python -m counterfactual.analysis.runs` in the dllm environment for local evidence. Inspect the relevant manifests and logs as needed. No files means no local evidence. A reported submission, scheduler state, a started attempt and validated results are different facts.
3. Preserve queued launch paths and immutable raw files. If a user asks only for an explanation, answer from the evidence without modifying the study.

## Make a change

- For new hypotheses allocate the next unused E-number in the ledger. Link a plan stating question, fixed controls, split, sample unit, primary comparisons, compute budget and what would change the decision. Record material changes to an existing protocol as a new version before pooling runs.
- Keep tensor operations in decoding, task I/O and grades in tasks, execution in experiments, Slurm settings in slurm and CPU summaries in analysis. Add tests around changed behavior. Preserve shared-state and paired design invariants.
- For new launch modes follow [recording conventions](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/results/README.md) and update the inventory and coverage checks. Only validate scripts with shell syntax checks or CPU fixtures. Avoid heavy scans on the login node.

## Report and close

- For E02 use `python -m counterfactual.analysis.runs --paired first` or `--paired full` for the requested scope. On duplicates identify verified files by job and attempt, then use `--jobs` with the chosen IDs. Do not silently select the newest retry. Check legacy records against job logs. Never equate a successful exit with a scientific conclusion.
- Keep tasks separate. State questions, sampled events, coverage, exclusions, fixes, breaks, comparison arm and costs. Events from one prompt are correlated. Use prompt-level uncertainty for inferential claims. Four initial questions per task establish operability only.
- For reviewed evidence, add or update one concise finding in /home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/findings using the [finding template](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/FINDING.md). Include job IDs and summary reference, limitations and decision. Keep the entire plan, research and results history local. Only code, tooling and methodology belong in Git. Do not stage files unless the user requests it.
- After material work update the current row and next action in the ledger, append a dated decision if the interpretation or protocol changed, and check Git scope. Keep the overview stable. Disclose missing evidence and avoid marking work complete on the basis of a plan.
