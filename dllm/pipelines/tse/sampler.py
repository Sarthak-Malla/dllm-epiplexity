"""Greedy trajectory-space soft ensembling on a shared LLaDA continuation.

Run through python -m dllm.pipelines.tse.eval.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from dllm.core.samplers.base import BaseSampler, BaseSamplerConfig, BaseSamplerOutput
from dllm.core.samplers.utils import get_num_transfer_tokens
from dllm.pipelines.tse.trace import summarize_step


@dataclass
class TSESamplerConfig(BaseSamplerConfig):
    max_new_tokens: int = 256
    steps: int = 64
    block_size: int | None = None
    alpha: float = 0.5
    temperature_a: float = 1.0
    temperature_b: float = 1.0
    position_source: str = "fused"
    token_source: str = "fused"
    suppress_tokens: tuple[int, ...] = ()

    def __post_init__(self):
        if min(self.max_new_tokens, self.steps) < 1:
            raise ValueError("max_new_tokens and steps must be positive")
        if self.block_size is not None and self.block_size != self.max_new_tokens:
            raise ValueError("TSE uses one canvas: block_size must equal max_new_tokens")
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        for temperature in (self.temperature_a, self.temperature_b):
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError("softmax temperatures must be finite and positive")
        for source in (self.position_source, self.token_source):
            if source not in {"a", "b", "fused"}:
                raise ValueError("position_source and token_source must be a, b, or fused")


@dataclass
class _PromptBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_lengths: torch.Tensor

    @classmethod
    def create(cls, prompts, continuation, pad_id):
        rows = [torch.cat((prompt, tail)) for prompt, tail in zip(prompts, continuation)]
        input_ids = pad_sequence(rows, batch_first=True, padding_value=pad_id)
        lengths = torch.tensor(
            [len(prompt) for prompt in prompts], device=continuation.device
        )
        positions = torch.arange(input_ids.size(1), device=continuation.device)
        attention_mask = positions[None, :] < lengths[:, None] + continuation.size(1)
        return cls(input_ids, attention_mask.long(), lengths)


@dataclass
class TSESampler(BaseSampler):
    @torch.no_grad()
    def sample(
        self,
        inputs: list[torch.Tensor | list[int]],
        config: TSESamplerConfig | None = None,
        *,
        auxiliary_inputs: list[torch.Tensor | list[int]] | None = None,
        trace_step: Callable[[dict], None] | None = None,
        trace_details: bool = False,
    ) -> BaseSamplerOutput | torch.Tensor:
        """Return continuation IDs on the shared canvas, optionally with its history."""
        config = config or TSESamplerConfig()
        if not inputs or (
            auxiliary_inputs is not None and len(auxiliary_inputs) != len(inputs)
        ):
            raise ValueError("provide a nonempty batch with one auxiliary prompt per input")

        if trace_step is not None and len(inputs) != 1:
            raise ValueError("TSE tracing requires batch size one")

        device = self.model.device
        mask_id = self.tokenizer.mask_token_id
        pad_id = self.tokenizer.pad_token_id
        if mask_id is None or pad_id is None:
            raise ValueError("TSE requires mask and pad token IDs")
        continuation = torch.full(
            (len(inputs), config.max_new_tokens), mask_id, device=device
        )

        sources = {"a": "a", "b": "b", "fused": "fused"}
        if config.alpha in (0, 1):
            sources["fused"] = "a" if config.alpha == 1 else "b"
        position_source = sources[config.position_source]
        token_source = sources[config.token_source]
        required = {position_source, token_source}
        if trace_step is not None:
            required.add("fused")
        if "fused" in required:
            required.update(("a", "b"))

        prompts = {}
        for name, batch in (("a", inputs), ("b", auxiliary_inputs)):
            if name in required:
                token_rows = inputs if batch is None else batch
                prompts[name] = [
                    torch.as_tensor(row, device=device, dtype=torch.long)
                    for row in token_rows
                ]
        same_prompts = "a" in prompts and "b" in prompts and all(
            torch.equal(a, b) for a, b in zip(prompts["a"], prompts["b"])
        )
        views = {
            name: _PromptBatch.create(rows, continuation, pad_id)
            for name, rows in prompts.items()
            if name != "b" or not same_prompts
        }

        histories = [continuation.clone()] if config.return_dict else None
        rows = torch.arange(len(inputs), device=device)[:, None]
        suppress = list(set(config.suppress_tokens) | {mask_id})
        offsets = torch.arange(config.max_new_tokens, device=device)[None, :]
        view_positions = {
            name: view.prompt_lengths[:, None] + offsets for name, view in views.items()
        }
        # The schedule sets the count. All remaining masks compete for those slots.
        transfers = get_num_transfer_tokens(
            torch.ones((1, config.max_new_tokens), dtype=torch.bool),
            config.steps,
            self.scheduler,
        )[0].tolist()

        for step, count in enumerate(transfers):
            logits = {
                name: self._canvas_logits(view, rows, view_positions[name], suppress)
                for name, view in views.items()
            }
            if same_prompts:
                logits["b"] = logits["a"]

            distributions = {}
            for name, temperature in (
                ("a", config.temperature_a),
                ("b", config.temperature_b),
            ):
                if name in required:
                    distributions[name] = torch.softmax(
                        logits[name] / temperature, dim=-1
                    )
            del logits
            if "fused" in required:
                distributions["fused"] = torch.lerp(
                    distributions["b"], distributions["a"], config.alpha
                )

            if trace_step is not None and count:
                trace_step(summarize_step(
                    distributions, continuation[0] == mask_id, count, step, trace_details,
                ))

            confidence = distributions[position_source].amax(dim=-1)
            proposals = distributions[token_source].argmax(dim=-1)
            del distributions
            confidence.masked_fill_(continuation != mask_id, -torch.inf)
            positions = confidence.topk(count, dim=1).indices
            continuation.scatter_(1, positions, proposals.gather(1, positions))

            for name, view in views.items():
                view.input_ids[rows, view_positions[name]] = continuation
            if histories is not None:
                histories.append(continuation.clone())

        if histories is not None:
            return BaseSamplerOutput(sequences=continuation, histories=histories)
        return continuation

    def _canvas_logits(self, view, rows, positions, suppress):
        output = self.model(view.input_ids, attention_mask=view.attention_mask)
        logits = output.logits[rows, positions].float()
        logits[..., suppress] = -torch.inf
        return logits

    def infill(self, *args, **kwargs):
        raise NotImplementedError("TSE currently supports appended generation only")
