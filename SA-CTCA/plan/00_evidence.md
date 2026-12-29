# Stage 00 evidence

Reference revision `b986c2a4a64c701cd1d909fd3e27f26540eaa1e3` on `dllm-ensemble`. The [seven-file CPU suite](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_baseline.md) passed 94/94 in 27.87 seconds. Python 3.10.21, PyTorch 2.6.0+cu124, Transformers 4.57.0 and pytest 9.1.1. The login shell lacks `~/.zshrc`, so this replay uses the installed Conda activation script.

```bash
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate /home/juan.guevara/.conda/envs/dllm
cd /home/juan.guevara/naruto/dllm-epiplexity/
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
PYTHONPATH=/home/juan.guevara/naruto/dllm-epiplexity/:/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests python /home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/replay.py
```

## Tokenizer and benchmark inputs

Read the cached main revisions and loaded each through [get_tokenizer](/home/juan.guevara/naruto/dllm-epiplexity/dllm/utils/models.py) offline. These identify the current local inputs. Historical benchmark checkpoint revisions require the original run manifests.

| Role | Cached revision | Tokenizer length | BOS / EOS and pad / mask | All special IDs returned by tokenizer |
|---|---|---:|---|---|
| A · GSAI-ML/LLaDA-8B-Instruct | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | 126349 | 126080 / 126081 / 126336 | 126080, 126081, 126082, 126336, 126340–126345 |
| B · Dream-org/Dream-v0-Instruct-7B | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` | 151667 | 151665 / 151643 / 151666 | 151665, 151643, 151666 |

For a single user turn `Hi` with generation prompt, A emits BOS, a user header, content, EOT and an assistant header. B adds the default system message “You are a helpful assistant.” and uses ChatML boundaries. Effective chat template SHA-256 digests are `00d6502fdc514eca02ed41408ebf576db6032cbc62b9689f04962870d57211d3` (A) and `44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5` (B).

Use the [Stage 07 task settings](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/07_evaluation.md) with A master/B auxiliary and the reverse. Configured C0 uses BF16, A on cuda:0, B on cuda:1, fusion on cuda:0, native temperatures 1, static alpha 0.5, sparse top-64 projection, greedy temperature 0, deterministic linear transfers and no optional begin suppression. The HumanEval LLaDA suppression override must be tracked separately. Both native masks and unassigned IDs are filtered. C0 counts available right masks across later blocks. C1–C4 restrict candidate spans to the current block.

## CPU reference traces

The [replay driver](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/replay.py) uses the existing toy tokenizer and fixed-logit model doubles, seed 0, CPU FP32, sparse top-3 projection and equal weights. At equal temperatures the toy logits failed to trigger the intended expansion. Setting B's temperature to 2 in both B control and ensemble fixtures exercises that case. A's temperature is 1. This adjustment applies only to the toy traces.

| Case | Forward calls A / B | Decoded output for each of two examples | Independent replay |
|---|---|---|---|
| Standalone A | 4 / 0 | `abababab` | Exact |
| C0 A master | 4 / 4 | `abababab` | Exact |
| Standalone B | 0 / 4 | `aaaa` | Exact |
| C0 B master | 4 / 4 | `aaab` | Exact |

Each block emitted `[[1,1],[1,1]]` (example × round). Two blocks gave four requested and four realized rounds. With A master the first `ab` commitment occupies two B pieces and leaves three masks in each view. The [frozen reference](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/reference.json) records native inputs, active and selected [batch, absolute column] coordinates, committed IDs, canvases, schedules, counts and outputs. A fresh Python process reproduced every field. These traces test CPU control flow. Real model inference and benchmark measurements belong to later stages.
