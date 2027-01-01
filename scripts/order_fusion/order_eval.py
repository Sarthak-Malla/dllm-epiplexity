"""lm-eval entry point for the order experiment. Uses GPUs, so only the user runs it, through
    sbatch scripts/order_fusion/slurms/order.slurm.sh TASK ORDER

Finished batches are kept in rows.jsonl, so the same command resumes after a time limit.
"""

import json
import time
from pathlib import Path

import torch
from lm_eval.__main__ import cli_evaluate, parse_eval_args, setup_parser
from lm_eval.api.registry import register_model
from tqdm import tqdm

from dllm.core.eval.mdlm import _parse_token_list
from dllm.pipelines.tse.eval import TSEEvalHarness
from order_sampler import OrderSampler


class OrderHarness(TSEEvalHarness):
    def __init__(self, rows, fuse="both", begin_suppress_tokens=None, **kwargs):
        # The parent rejects suppression for two models, so set it after loading.
        super().__init__(**kwargs)
        self.config.begin_suppress_tokens = _parse_token_list(begin_suppress_tokens)
        old = self.sampler
        self.sampler = OrderSampler(old.model_a, old.model_b, old.tokenizer, old.model_a_device, old.model_b_device)
        self.sampler.fuse = fuse
        self.rows = Path(rows)

    def generate_until(self, requests):
        done = [json.loads(line) for line in self.rows.open()] if self.rows.exists() else []
        if [r["doc_id"] for r in done] != [r.doc_id for r in requests[: len(done)]]:
            raise ValueError(f"{self.rows} holds other questions")
        settings = {"max_new_tokens": self.config.max_new_tokens, "steps": self.config.steps,
                    "block_size": self.config.block_size,
                    "begin_suppress_tokens": self.config.begin_suppress_tokens}
        with self.rows.open("a") as out:
            for start in tqdm(range(len(done), len(requests), self.batch_size), desc="Order generation"):
                batch = requests[start : start + self.batch_size]
                contexts, options = zip(*[r.args for r in batch])
                prompts, _ = self._encode_prompts(contexts)
                begin = time.perf_counter()
                canvas = self.sampler.sample(prompts, **settings)
                seconds = (time.perf_counter() - begin) / len(batch)
                texts = self._decode_outputs(canvas, prompts, options)
                # One write per batch, so a stopped job never leaves part of a batch.
                rows = [{"doc_id": r.doc_id, "text": t, "passes": self.sampler.passes, "seconds": seconds, **record}
                        for r, t, record in zip(batch, texts, self.sampler.records)]
                out.write("".join(json.dumps(row) + "\n" for row in rows))
                out.flush()
                done += rows
        if torch.cuda.is_available():
            peaks = [f"{torch.cuda.max_memory_allocated(i) / 2**30:.1f}" for i in range(torch.cuda.device_count())]
            print(f"Peak memory per GPU {' and '.join(peaks)} GiB, "
                  f"{sum(r['seconds'] for r in done) / max(1, len(done)):.1f} s per question", flush=True)
        return [row["text"] for row in done]


register_model("order_llada")(OrderHarness)

if __name__ == "__main__":
    cli_evaluate(parse_eval_args(setup_parser()))
