"""Greedy trajectory-space soft ensembling on a shared LLaDA continuation.

Run through python -m dllm.pipelines.tse.eval.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedModel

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
    fusion_window: str = "full"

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
        if self.fusion_window != "full" and (
            self.position_source != "fused" or self.token_source != "fused"
            or not 0 < self.alpha < 1
        ):
            raise ValueError("A partial fusion window requires both sources fused and 0 < alpha < 1")
        self.fusion_bounds()

    def fusion_bounds(self):
        """Parse a zero-based, half-open step interval for a fixed fusion window."""
        if self.fusion_window in {"full", "early", "late"}:
            return None
        try:
            start, stop = map(int, self.fusion_window.split(":"))
        except ValueError as error:
            raise ValueError("fusion_window must be full, early, late, or START:STOP") from error
        if not 0 <= start < stop <= self.steps:
            raise ValueError("Fusion interval must satisfy 0 <= START < STOP <= steps")
        return start, stop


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
    auxiliary_model: PreTrainedModel | None = None
    commit_transform: Callable[
        [int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ] | None = None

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

        models = {"a": self.model, "b": self.auxiliary_model or self.model}
        views = {}
        for name, batch in (("a", inputs), ("b", auxiliary_inputs)):
            if name in required:
                view_device = models[name].device
                token_rows = inputs if batch is None else batch
                prompts = [
                    torch.as_tensor(row, device=view_device, dtype=torch.long)
                    for row in token_rows
                ]
                views[name] = _PromptBatch.create(prompts, continuation.to(view_device), pad_id)

        histories = [continuation.clone()] if config.return_dict else None
        rows = {
            name: torch.arange(len(inputs), device=view.input_ids.device)[:, None]
            for name, view in views.items()
        }
        suppress = list(set(config.suppress_tokens) | {mask_id})
        view_positions = {
            name: view.prompt_lengths[:, None]
            + torch.arange(config.max_new_tokens, device=view.input_ids.device)[None, :]
            for name, view in views.items()
        }
        temperatures = {"a": config.temperature_a, "b": config.temperature_b}
        # The schedule sets the count. All remaining masks compete for those slots.
        transfers = get_num_transfer_tokens(
            torch.ones((1, config.max_new_tokens), dtype=torch.bool),
            config.steps,
            self.scheduler,
        )[0].tolist()

        filled = 0
        windowed = config.fusion_window != "full"
        bounds = config.fusion_bounds()
        if bounds is not None and bounds[1] > len(transfers):
            raise ValueError("Fusion interval exceeds the number of scheduled commits")
        for step, count in enumerate(transfers):
            progress_bin = 10 * filled // config.max_new_tokens
            if bounds is not None:
                active = bounds[0] <= step < bounds[1]
            else:
                active = not windowed or (progress_bin == 0) == (config.fusion_window == "early")
            step_required = required if active else {"a"}
            distributions = {}
            for name, view in views.items():
                if name not in step_required:
                    continue
                if windowed and name == "b":
                    view.input_ids[rows[name], view_positions[name]] = continuation.to(view.input_ids.device)
                logits = self._canvas_logits(models[name], view, rows[name], view_positions[name], suppress)
                distributions[name] = torch.softmax(logits / temperatures[name], dim=-1).to(device)
                del logits
            if "fused" in step_required:
                distributions["fused"] = torch.lerp(
                    distributions["b"], distributions["a"], config.alpha
                )

            trace = None
            if trace_step is not None and count:
                if active:
                    trace = summarize_step(
                        distributions, continuation[0] == mask_id, count, step, trace_details,
                    )
                else:
                    trace = {
                        "step": step,
                        "masks_remaining": config.max_new_tokens - filled,
                        "fraction_filled": filled / config.max_new_tokens,
                        "progress_bin": progress_bin,
                    }

            confidence = distributions[position_source if active else "a"].amax(dim=-1)
            proposals = distributions[token_source if active else "a"].argmax(dim=-1)
            del distributions
            confidence.masked_fill_(continuation != mask_id, -torch.inf)
            positions = confidence.topk(count, dim=1).indices
            tokens = proposals.gather(1, positions)
            if self.commit_transform is not None:
                positions, tokens = self.commit_transform(step, positions, tokens)
            continuation.scatter_(1, positions, tokens)
            if trace is not None:
                if windowed:
                    trace.update(fusion_active=active, committed_positions=positions[0].tolist(),
                                 committed_token_ids=tokens[0].tolist())
                trace_step(trace)
            filled += count

            for name, view in views.items():
                if windowed and name == "b":
                    continue
                view.input_ids[rows[name], view_positions[name]] = continuation.to(view.input_ids.device)
            if histories is not None:
                histories.append(continuation.clone())

        if histories is not None:
            return BaseSamplerOutput(sequences=continuation, histories=histories)
        return continuation

    @staticmethod
    def _canvas_logits(model, view, rows, positions, suppress):
        output = model(view.input_ids, attention_mask=view.attention_mask)
        logits = output.logits[rows, positions].float()
        logits[..., suppress] = -torch.inf
        return logits

    def infill(self, *args, **kwargs):
        raise NotImplementedError("TSE currently supports appended generation only")
