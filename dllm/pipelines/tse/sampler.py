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
from dllm.pipelines.tse.trace import jensen_shannon_divergence, summarize_step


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
    disagreement_penalty: float = 0.0
    log_prob: bool = False

    def __post_init__(self):
        if min(self.max_new_tokens, self.steps) < 1:
            raise ValueError("max_new_tokens and steps must be positive")
        if self.block_size is not None:
            if not 1 <= self.block_size <= self.max_new_tokens:
                raise ValueError("block_size must be between 1 and max_new_tokens")
            if math.ceil(self.max_new_tokens / self.block_size) > self.steps:
                raise ValueError("steps must provide at least one step per block")
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if not math.isfinite(self.disagreement_penalty) or self.disagreement_penalty < 0:
            raise ValueError("disagreement_penalty must be finite and nonnegative")
        if self.disagreement_penalty and (
            self.position_source != "fused" or self.token_source != "fused"
            or not 0 < self.alpha < 1
        ):
            raise ValueError("A disagreement penalty requires fused positions and tokens from both views")
        if self.log_prob and (
            self.position_source != "fused" or self.token_source != "fused"
            or not 0 < self.alpha < 1 or self.disagreement_penalty != 0
        ):
            raise ValueError("Log-probability pooling requires both views, fused positions and tokens, and zero JSD penalty")
        for temperature in (self.temperature_a, self.temperature_b):
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError("softmax temperatures must be finite and positive")
        for source in (self.position_source, self.token_source):
            if source not in {"a", "b", "fused"}:
                raise ValueError("position_source and token_source must be a, b, or fused")
        if self.fusion_window not in {"full", "early", "late"}:
            raise ValueError("fusion_window must be full, early, or late")
        if self.fusion_window != "full" and (
            self.position_source != "fused" or self.token_source != "fused"
            or not 0 < self.alpha < 1
        ):
            raise ValueError("A partial fusion window requires both sources fused and 0 < alpha < 1")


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

    @torch.no_grad()
    def sample(
        self,
        inputs: list[torch.Tensor | list[int]],
        config: TSESamplerConfig | None = None,
        *,
        auxiliary_inputs: list[torch.Tensor | list[int]] | None = None,
        trace_step: Callable[[dict], None] | None = None,
        trace_details: bool = False,
        trace_distributions: bool = True,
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
        if trace_step is not None and trace_distributions:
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
        block_size = config.block_size or config.max_new_tokens
        num_blocks = math.ceil(config.max_new_tokens / block_size)
        steps_per_block, extra_steps = divmod(config.steps, num_blocks)
        transfers = []
        for block in range(num_blocks):
            start = block * block_size
            end = min(start + block_size, config.max_new_tokens)
            counts = get_num_transfer_tokens(
                torch.ones((1, end - start), dtype=torch.bool),
                steps_per_block + (block < extra_steps),
                self.scheduler,
            )[0].tolist()
            transfers.extend((end, count) for count in counts)

        filled = 0
        windowed = config.fusion_window != "full"
        for step, (block_end, count) in enumerate(transfers):
            progress_bin = 10 * filled // config.max_new_tokens
            active = not windowed or (progress_bin == 0) == (config.fusion_window == "early")
            step_required = required if active else {"a"}
            geometric = active and config.log_prob
            normalize = torch.log_softmax if geometric else torch.softmax
            distributions = {}
            for name, view in views.items():
                if name not in step_required:
                    continue
                if windowed and name == "b":
                    view.input_ids[rows[name], view_positions[name]] = continuation.to(view.input_ids.device)
                logits = self._canvas_logits(models[name], view, rows[name], view_positions[name], suppress)
                distributions[name] = normalize(logits / temperatures[name], dim=-1).to(device)
                del logits
            if geometric:
                # Both weights are positive, so shared suppressed logits stay at -inf.
                pooled = config.alpha * distributions["a"] + (1 - config.alpha) * distributions["b"]
                distributions["fused"] = pooled.softmax(dim=-1)
                del pooled
                if trace_step is not None and trace_distributions:
                    distributions["a"] = distributions["a"].exp()
                    distributions["b"] = distributions["b"].exp()
            elif "fused" in step_required:
                distributions["fused"] = torch.lerp(
                    distributions["b"], distributions["a"], config.alpha
                )

            eligible = continuation == mask_id
            eligible[:, block_end:] = False
            trace = None
            if trace_step is not None and (count or not trace_distributions):
                trace = {}
                if active and trace_distributions:
                    trace = summarize_step(
                        distributions, eligible[0], count, step, trace_details,
                    )
                trace.update(
                    step=step,
                    masks_remaining=config.max_new_tokens - filled,
                    fraction_filled=filled / config.max_new_tokens,
                    progress_bin=progress_bin,
                )

            confidence = distributions[position_source if active else "a"].amax(dim=-1)
            proposals = distributions[token_source if active else "a"].argmax(dim=-1)
            priority = confidence
            penalize = active and config.disagreement_penalty > 0
            if penalize:
                jsd = self._eligible_jsd(distributions["a"], distributions["b"], eligible)
                priority = confidence - config.disagreement_penalty * jsd
            del distributions
            positions = priority.masked_fill_(~eligible, -torch.inf).topk(count, dim=1).indices
            tokens = proposals.gather(1, positions)
            continuation.scatter_(1, positions, tokens)
            if trace is not None:
                if windowed or not trace_distributions or penalize or geometric:
                    trace.update(
                        fusion_active="fused" in step_required,
                        committed_positions=positions[0].tolist(),
                        committed_token_ids=tokens[0].tolist(),
                    )
                if geometric:
                    trace.update(
                        log_prob=True,
                        committed_fused_confidence=confidence.gather(1, positions)[0].tolist(),
                    )
                if penalize:
                    unpenalized = confidence.masked_fill(~eligible, -torch.inf).topk(count, dim=1).indices
                    trace.update(
                        disagreement_penalty=config.disagreement_penalty,
                        mean_eligible_jsd=jsd[eligible].mean().item(),
                        unpenalized_positions=unpenalized[0].tolist(),
                        committed_jsd=jsd.gather(1, positions)[0].tolist(),
                        committed_fused_confidence=confidence.gather(1, positions)[0].tolist(),
                        committed_priority=priority.gather(1, positions)[0].tolist(),
                    )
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
    def _eligible_jsd(a, b, eligible):
        jsd = a.new_zeros(eligible.shape)
        # Bound temporary full-vocabulary tensors when using a large canvas.
        for slots in eligible.nonzero().split(16):
            rows, cols = slots.unbind(dim=1)
            jsd[rows, cols] = jensen_shannon_divergence(a[rows, cols], b[rows, cols])
        return jsd

    @staticmethod
    def _canvas_logits(model, view, rows, positions, suppress):
        output = model(view.input_ids, attention_mask=view.attention_mask)
        logits = output.logits[rows, positions].float()
        logits[..., suppress] = -torch.inf
        return logits

    def infill(self, *args, **kwargs):
        raise NotImplementedError("TSE currently supports appended generation only")
