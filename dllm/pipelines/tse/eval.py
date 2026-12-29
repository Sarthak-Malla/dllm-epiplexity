"""Evaluate TSE with python -m dllm.pipelines.tse.eval --help."""

import hashlib
import json
import socket
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.utils import handle_stop_sequences
from lm_eval.utils import handle_non_serializable, hash_string
from tqdm import tqdm

from dllm import utils
from dllm.core.eval.base import BaseEvalHarness
from dllm.core.eval.mdlm import _parse_token_list
from dllm.pipelines.llada.eval import LLaDAEvalConfig
from dllm.pipelines.tse.sampler import TSESampler, TSESamplerConfig
from dllm.pipelines.tse.study import StudyLog, verify_saved_results


class _PairedPrompt(str):
    """Carry the second rendered prompt through lm-eval's request construction."""

    def __new__(cls, primary: str, auxiliary: str | None = None):
        prompt = super().__new__(cls, primary)
        prompt.auxiliary = auxiliary
        return prompt


@register_model("llada_tse")
class LLaDATSEEvalHarness(BaseEvalHarness):
    def __init__(
        self, instruction_a: str = "", instruction_b: str = "",
        study_manifest: str = "", study_arm: str = "", study_output: str = "",
        pretrained_b: str = "", trace_output: str = "",
        **kwargs,
    ):
        self.instruction_a = instruction_a
        self.instruction_b = instruction_b
        self.pretrained_b = pretrained_b
        kwargs["suppress_tokens"] = tuple(
            _parse_token_list(kwargs.get("suppress_tokens"))
        )
        for flag in ("temperature", "cfg_scale", "begin_suppress_tokens"):
            if kwargs.get(flag):
                raise ValueError(f"{flag} is unsupported by the greedy TSE pilot")
        if pretrained_b and (
            torch.device(kwargs.get("device", "cuda")).type != "cuda" or torch.cuda.device_count() < 2
        ):
            raise ValueError("Two-checkpoint TSE requires two visible CUDA GPUs")
        if study_manifest:
            print(f"Checking CUDA on {socket.gethostname()}", flush=True)
            try:
                torch.cuda.init()
            except RuntimeError as error:
                raise RuntimeError(
                    f"CUDA failed to initialize on {socket.gethostname()} before loading LLaDA"
                ) from error
            print("CUDA ready. Loading LLaDA.", flush=True)
        super().__init__(
            eval_config=LLaDAEvalConfig(batch_size=1),
            sampler_config=TSESamplerConfig(),
            sampler_cls=TSESampler,
            **kwargs,
        )
        self.context_limit = int(kwargs.get("max_length", LLaDAEvalConfig.max_length))
        self.trace_output = Path(trace_output) if trace_output else None
        if self.trace_output is not None:
            if study_manifest or self.batch_size != 1 or self.world_size != 1:
                raise ValueError("trace_output requires batch size one, one process, and no GSM8K study")
            self.trace_output.touch(exist_ok=False)
        self.study = None
        if study_manifest:
            if self.batch_size != 1 or self.world_size != 1:
                raise ValueError("The GSM8K study requires batch size one and one process per arm")
            print("LLaDA loaded. Preparing GSM8K.", flush=True)
            self.study = StudyLog(study_manifest, study_arm, study_output)
        if pretrained_b:
            if self.world_size != 1:
                raise ValueError("Two-checkpoint TSE requires a single process")
            auxiliary_args = replace(self.model_args, model_name_or_path=pretrained_b)
            auxiliary_tokenizer = utils.get_tokenizer(auxiliary_args)
            self._check_auxiliary_tokenizer(auxiliary_tokenizer)
            auxiliary_device = torch.device("cuda", 1 if self.model.device.index == 0 else 0)
            auxiliary_model = utils.get_model(auxiliary_args, device_map={"": auxiliary_device}).eval()
            if auxiliary_model.device != auxiliary_device:
                raise RuntimeError(f"Expected auxiliary LLaDA on {auxiliary_device}, got {auxiliary_model.device}")
            if auxiliary_model.config.vocab_size != self.model.config.vocab_size:
                raise ValueError("TSE checkpoints must have the same output vocabulary size")
            self.sampler.auxiliary_model = auxiliary_model
            print(f"TSE checkpoint devices: A={self.model.device}, B={auxiliary_model.device}", flush=True)

    def _check_auxiliary_tokenizer(self, auxiliary_tokenizer):
        shared_fields = (
            "chat_template", "mask_token_id", "pad_token_id", "bos_token_id", "eos_token_id",
        )
        if self.tokenizer.get_vocab() != auxiliary_tokenizer.get_vocab() or any(
            getattr(self.tokenizer, name) != getattr(auxiliary_tokenizer, name)
            for name in shared_fields
        ):
            raise ValueError("TSE checkpoints must share the tokenizer vocabulary and chat format")

    @property
    def tokenizer_name(self):
        config = [self.instruction_a, self.instruction_b, asdict(self.sampler_config)]
        if self.pretrained_b:
            config.append(self.pretrained_b)
        settings = json.dumps(config, sort_keys=True)
        suffix = hashlib.sha256(settings.encode()).hexdigest()[:16]
        return f"{super().tokenizer_name}__tse_{suffix}"

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        last_user = next(
            index
            for index in reversed(range(len(chat_history)))
            if chat_history[index]["role"] == "user"
        )

        render_chat = super().apply_chat_template

        def render(instruction):
            history = list(chat_history)
            message = history[last_user]
            if instruction:
                history[last_user] = {
                    **message,
                    "content": f"{instruction}\n\n{message['content']}",
                }
            return render_chat(
                history, add_generation_prompt=add_generation_prompt
            )

        return _PairedPrompt(render(self.instruction_a), render(self.instruction_b))

    @torch.no_grad()
    def generate_until(self, requests):
        outputs = []
        for start in tqdm(range(0, len(requests), self.batch_size), desc="TSE generation"):
            batch = requests[start : start + self.batch_size]
            contexts, generation_args = zip(*(request.args for request in batch))
            if (self.instruction_a or self.instruction_b) and any(
                not isinstance(context, _PairedPrompt) or context.auxiliary is None
                for context in contexts
            ):
                raise ValueError("paired instructions require --apply_chat_template")

            primary = [self.tokenizer(str(context))["input_ids"] for context in contexts]
            auxiliary = [
                self.tokenizer(getattr(context, "auxiliary", None) or str(context))[
                    "input_ids"
                ]
                for context in contexts
            ]
            if any(
                len(prompt) + self.sampler_config.max_new_tokens > self.context_limit
                for prompt in primary + auxiliary
            ):
                raise ValueError("prompt plus continuation exceeds max_length")

            trace = []
            sample_args = {}
            started = time.monotonic()
            windowed = self.sampler_config.fusion_window != "full"
            if self.trace_output is not None:
                sample_args = {"trace_step": trace.append, "trace_distributions": False}
            elif self.study is not None and (windowed or self.study.arm == self.study.trace_arm):
                doc_id = self.study.ids[batch[0].doc_id]
                sample_args = {
                    "trace_step": trace.append,
                    "trace_details": doc_id in self.study.diagnostic_ids,
                }
            continuation = self.sampler.sample(
                primary, self.sampler_config, auxiliary_inputs=auxiliary, **sample_args
            )
            if (
                sample_args
                and (self.trace_output is not None or self.pretrained_b or windowed)
                and len(trace) != self.sampler_config.steps
            ):
                raise RuntimeError("Incomplete decoding trace")
            if self.sampler_config.return_dict:
                continuation = continuation.sequences
            stop_ids = {
                self.tokenizer.eos_token_id,
                getattr(self.tokenizer, "eot_token_id", None),
            }
            for tokens, args, request in zip(continuation.tolist(), generation_args, batch):
                stop = next(
                    (i for i, token in enumerate(tokens) if token in stop_ids),
                    len(tokens),
                )
                answer = self.tokenizer.decode(tokens[:stop], skip_special_tokens=True)
                stops = handle_stop_sequences(
                    args.get("until"), None
                )
                end = min(
                    (index for stop in stops if stop and (index := answer.find(stop)) >= 0),
                    default=len(answer),
                )
                response = answer[:end]
                if self.study is not None:
                    self.study.record(request, response, time.monotonic() - started, trace)
                if self.trace_output is not None:
                    row = {
                        "task": request.task_name,
                        "doc_id": request.doc_id,
                        "doc_hash": hash_string(json.dumps(
                            request.doc, indent=2, default=handle_non_serializable, ensure_ascii=False,
                        )),
                        "prompt_hash": hash_string(str(request.args[0])),
                        "response": response,
                        "seconds": time.monotonic() - started,
                        "trace": trace,
                    }
                    with self.trace_output.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                outputs.append(response)
        return outputs


if __name__ == "__main__":
    import os

    cli_evaluate()
    if study_output := os.environ.get("TSE_STUDY_OUTPUT"):
        print(f"Verified {verify_saved_results(study_output)} streamed GSM8K results.")
