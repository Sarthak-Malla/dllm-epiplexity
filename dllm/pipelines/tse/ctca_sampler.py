"""Heterogeneous two-model TSE sampling with CTCA.

Run the CPU integration tests with:
    pytest scripts/tests/test_ctca_sampler.py -v
"""

import math
import os
from collections.abc import Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Callable

import torch

from dllm.core.samplers.utils import get_num_transfer_tokens
from dllm.core.schedulers import LinearAlphaScheduler
from dllm.pipelines.tse.ctca import (
    CanvasRunCache,
    CrossTokenizerAligner,
    ModelCanvasView,
    build_model_canvas_view,
)
from dllm.pipelines.tse.ctca.native import (
    CTCA_ALIGNMENTS,
    NativeRows,
    SpanSearchConfig,
    paired_positions,
    position_candidates,
    region_boundaries,
    validate_input,
    validate_schedule,
    validate_span_sampling,
)
from dllm.pipelines.tse.ctca.alignment import align_regions
from dllm.pipelines.tse.ctca.candidates import discover_candidates
from dllm.pipelines.tse.ctca.projection import projection_token_mask
from dllm.pipelines.tse.ctca.span_fusion import fuse_spans

from .divergence import entropy
from .fusion import fuse_probabilities, logits_to_probabilities
from .scoring import baseline_candidates, distribution_consensus, fused_confidence
from .selection import commit_tokens, generation_mask, select_positions
from .utils import forward_token_logits, initialize_canvas, timer
from .weighting import pairwise_weights


def _high_entropy_rows(probabilities, positions, batch_size, epsilon):
    """Draw a 70–80% gate per example and step using the seeded PyTorch RNG."""
    draws = torch.rand(batch_size, 2, device="cpu").tolist()
    values = entropy(probabilities, epsilon)
    samples = positions[:, 0].to(values.device)
    chosen = torch.zeros_like(values, dtype=torch.bool)
    for sample, (noise, rounding) in enumerate(draws):
        rows = (samples == sample).nonzero(as_tuple=True)[0]
        order = torch.argsort(values[rows], descending=True, stable=True)
        # Stochastic rounding keeps the expected fraction at 75% even for tiny blocks.
        count = math.floor(len(rows) * (0.70 + 0.10 * noise) + rounding)
        chosen[rows[order[:count]]] = True
    return chosen


class _StablePredictions:
    """Track consecutive fused winners at absolute positions within a batch."""

    def __init__(self, canvas):
        self.previous = torch.full_like(canvas, -1)
        self.streak = torch.zeros_like(canvas)

    def extra_commits(self, positions, tokens, scheduled):
        index = tuple(positions.T)
        self.streak[index] = torch.where(
            self.previous[index] == tokens, self.streak[index] + 1, 1
        )
        self.previous[index] = tokens
        # Scheduled slots are already committed and cannot be counted twice.
        self.streak[tuple(scheduled.T)] = 0
        extra = self.streak[index] >= 3
        return positions[extra], tokens[extra]


class CTCATSESampler:
    """Run two masked-diffusion models on native tokenizer canvases."""

    def __init__(
        self,
        master_model: torch.nn.Module,
        auxiliary_model: torch.nn.Module,
        master_tokenizer,
        auxiliary_tokenizer,
        master_device: str,
        auxiliary_device: str,
        *,
        master_id: str,
        auxiliary_id: str,
        cache_dir: str | None = ".cache/ctca",
        force_rebuild: bool = True,
        anchor_temperature: float = 0.01,
        projection_temperature: float = 0.05,
        projection_chunk_size: int = 2500,
        projection_mode: str = "sparse_topk",
        projection_top_k: int = 64,
        num_anchors: int | str = "auto",
        min_anchors: int = 128,
        master_cache_id: str | None = None,
        auxiliary_cache_id: str | None = None,
        fusion_device: str | None = None,
        alignment: str = "legacy",
        span_search: SpanSearchConfig = SpanSearchConfig(),
    ) -> None:
        if master_id not in {"a", "b"} or auxiliary_id not in {"a", "b"}:
            raise ValueError("master_id and auxiliary_id must be 'a' or 'b'")
        if master_id == auxiliary_id:
            raise ValueError("master_id and auxiliary_id must be different")
        if alignment not in CTCA_ALIGNMENTS:
            raise ValueError(f"Unknown CTCA alignment {alignment!r}")

        with timer("ctca.init.model_to_device"):
            self.master_model = master_model.to(master_device).eval()
            self.auxiliary_model = auxiliary_model.to(auxiliary_device).eval()
        self.master_tokenizer = master_tokenizer
        self.auxiliary_tokenizer = auxiliary_tokenizer
        self.master_device = torch.device(master_device)
        self.auxiliary_device = torch.device(auxiliary_device)
        self.master_id = master_id
        self.auxiliary_id = auxiliary_id
        self.scheduler = LinearAlphaScheduler()
        self.last_aligned_probabilities: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        self._valid_token_id_masks: dict[tuple[int, int, str], torch.Tensor] = {}
        self.fusion_device = torch.device(fusion_device or self.master_device)
        self.alignment = alignment
        self.span_search = span_search
        self.ctca_projection_diagnostics = {}
        if alignment != "legacy":
            # Same-index controls share the native candidate pipeline.
            if alignment == "c1":
                self.span_search = replace(span_search, band=0, max_length=1)
            elif alignment == "c2":
                self.span_search = replace(span_search, band=0)
            return

        master_embeddings = self.master_model.get_input_embeddings().weight.detach()
        auxiliary_embeddings = (
            self.auxiliary_model.get_input_embeddings().weight.detach()
        )
        master_cache_id = _checkpoint_cache_id(master_model, master_cache_id)
        auxiliary_cache_id = _checkpoint_cache_id(auxiliary_model, auxiliary_cache_id)
        with timer("ctca.init.aligner"):
            self.aligner = CrossTokenizerAligner(
                master_tokenizer,
                master_embeddings,
                master_id=master_cache_id or master_id,
                cache_dir=cache_dir if master_cache_id and auxiliary_cache_id else None,
                force_rebuild=force_rebuild,
            )
            self.aligner.register_auxiliary_model(
                auxiliary_cache_id or auxiliary_id,
                auxiliary_tokenizer,
                auxiliary_embeddings,
                anchor_temperature=anchor_temperature,
                temperature=projection_temperature,
                chunk_size=projection_chunk_size,
                projection_mode=projection_mode,
                projection_top_k=projection_top_k,
                num_anchors=num_anchors,
                min_anchors=min_anchors,
            )
        self._aligner_auxiliary_id = auxiliary_cache_id or auxiliary_id
        self.aligner.warm_projection_cache(self._aligner_auxiliary_id, self.fusion_device)
        self.ctca_projection_diagnostics = self.aligner.projection_diagnostics(
            self._aligner_auxiliary_id
        )

    def _valid_token_id_mask(
        self,
        tokenizer,
        vocabulary_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return the IDs eligible for generation in this model vocabulary."""
        key = (id(tokenizer), vocabulary_size, str(device))
        cached = self._valid_token_id_masks.get(key)
        if cached is not None:
            return cached

        mask = projection_token_mask(tokenizer, vocabulary_size).to(device)
        self._valid_token_id_masks[key] = mask
        return mask

    def _model_probabilities(
        self,
        logits: torch.Tensor,
        tokenizer,
        temperature: float,
    ) -> torch.Tensor:
        """Convert native output logits over assigned non-mask IDs."""
        return logits_to_probabilities(
            logits,
            temperature,
            allowed_tokens=self._valid_token_id_mask(
                tokenizer, logits.shape[-1], logits.device
            ),
        )

    def _derive_auxiliary_prompt(self, master_prompt: torch.Tensor) -> torch.Tensor:
        text = self.master_tokenizer.decode(
            master_prompt.tolist(),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        encoded = self.auxiliary_tokenizer(text, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return torch.as_tensor(input_ids, dtype=torch.long)

    def _canvas_worker_count(self, batch_size: int) -> int:
        configured = os.environ.get("CTCA_CANVAS_WORKERS")
        if configured is not None:
            worker_count = int(configured)
        else:
            worker_count = min(batch_size, os.cpu_count() or 1, 8)
        return max(1, min(batch_size, worker_count))

    def _build_auxiliary_batch(
        self,
        canvas: torch.Tensor,
        prompt_lens: Sequence[int],
        auxiliary_prompts: Sequence[torch.Tensor],
        max_new_tokens: int,
        projection_range: range,
        auxiliary_run_caches: Sequence[CanvasRunCache] | None = None,
        canvas_executor: Executor | None = None,
        verify_runs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[ModelCanvasView]]:
        # Move one batch to the host before tokenizer work begins.
        cpu_canvas = canvas.cpu()

        def build_view(sample_index: int) -> ModelCanvasView:
            prompt_len = prompt_lens[sample_index]
            run_cache = (
                auxiliary_run_caches[sample_index]
                if auxiliary_run_caches is not None
                else None
            )
            generated = cpu_canvas[
                sample_index, prompt_len : prompt_len + max_new_tokens
            ]
            return build_model_canvas_view(
                auxiliary_prompts[sample_index],
                generated,
                master_tokenizer=self.master_tokenizer,
                model_tokenizer=self.auxiliary_tokenizer,
                master_mask_token_id=self.master_tokenizer.mask_token_id,
                model_mask_token_id=self.auxiliary_tokenizer.mask_token_id,
                run_cache=run_cache,
                master_range=projection_range,
                verify_runs=verify_runs,
                build_overlap=not verify_runs,
            )

        with timer("ctca.auxiliary_batch.build_views"):
            sample_indices = range(len(prompt_lens))
            if canvas_executor is None:
                views = [build_view(sample_index) for sample_index in sample_indices]
            else:
                views = list(canvas_executor.map(build_view, sample_indices))

        with timer("ctca.auxiliary_batch.pad_and_copy"):
            pad_token_id = self.auxiliary_tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.auxiliary_tokenizer.eos_token_id
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [view.input_ids for view in views],
                batch_first=True,
                padding_value=pad_token_id,
            ).to(self.auxiliary_device)
            attention_mask = torch.nn.utils.rnn.pad_sequence(
                [view.attention_mask for view in views], batch_first=True
            ).to(self.auxiliary_device)
        return input_ids, attention_mask, views

    def _forward_native_logits(
        self, canvas, attention_mask, prompt_lens, auxiliary_prompts, max_new_tokens,
        projection_range, auxiliary_run_caches, canvas_executor, *, verify_runs=False,
    ):
        with timer("ctca.forward.build_auxiliary_batch"):
            auxiliary_ids, auxiliary_mask, views = self._build_auxiliary_batch(
                canvas, prompt_lens, auxiliary_prompts, max_new_tokens, projection_range,
                auxiliary_run_caches, canvas_executor, verify_runs=verify_runs,
            )
        if verify_runs:
            validate_input(canvas, self.master_model, self.master_tokenizer)
            validate_input(auxiliary_ids, self.auxiliary_model, self.auxiliary_tokenizer)
        with timer("ctca.forward.master"):
            master_logits = forward_token_logits(self.master_model, canvas, attention_mask)
        with timer("ctca.forward.auxiliary"):
            auxiliary_logits = forward_token_logits(
                self.auxiliary_model, auxiliary_ids, auxiliary_mask
            )
        return master_logits, auxiliary_logits, views

    @torch.no_grad()
    def _forward_native_rows(
        self,
        canvas: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lens: Sequence[int],
        auxiliary_prompts: Sequence[torch.Tensor],
        max_new_tokens: int,
        *,
        block: range,
        search: SpanSearchConfig = SpanSearchConfig(),
        temperature_master: float = 1.0,
        temperature_auxiliary: float = 1.0,
        fusion_device: torch.device | None = None,
        auxiliary_run_caches: Sequence[CanvasRunCache] | None = None,
        canvas_executor: Executor | None = None,
    ) -> NativeRows:
        """Gather full native distributions for proposed spans before any projection."""
        if not (block.step == 1 and 0 <= block.start < block.stop <= max_new_tokens):
            raise ValueError("Invalid active block")
        if (canvas.ndim != 2 or canvas.shape != attention_mask.shape or not len(canvas)
                or len(canvas) != len(prompt_lens) or len(canvas) != len(auxiliary_prompts)
                or any(p < 0 or p + max_new_tokens > canvas.shape[1] for p in prompt_lens)):
            raise ValueError("Invalid canvas or prompt dimensions")
        for temperature in (temperature_master, temperature_auxiliary):
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError("Native temperatures must be finite and positive")
        device = fusion_device or self.fusion_device
        master_logits, auxiliary_logits, views = self._forward_native_logits(
            canvas, attention_mask, prompt_lens, auxiliary_prompts, max_new_tokens,
            block, auxiliary_run_caches, canvas_executor, verify_runs=True,
        )
        masks = generation_mask(
            canvas, prompt_lens, range(max_new_tokens), self.master_tokenizer.mask_token_id
        )
        master_pos, auxiliary_pos, regions = paired_positions(
            views, prompt_lens, masks, self.auxiliary_tokenizer.mask_token_id, block
        )
        master = self._model_probabilities(
            master_logits[tuple(master_pos.T)].to(device), self.master_tokenizer, temperature_master
        )
        indices = auxiliary_pos.to(auxiliary_logits.device)
        logits = auxiliary_logits[tuple(indices.T)].to(device)
        allowed = self._valid_token_id_mask(self.auxiliary_tokenizer, logits.shape[-1], device)
        invalid = (~torch.isfinite(logits.float() / temperature_auxiliary) & allowed).any(dim=1)
        # A zero row has no candidate support. Never turn malformed evidence into a vote.
        logits[invalid] = 0
        auxiliary = self._model_probabilities(
            logits, self.auxiliary_tokenizer, temperature_auxiliary
        )
        auxiliary[invalid] = 0
        return NativeRows(
            master, auxiliary,
            position_candidates(master, self.master_tokenizer.all_special_ids, search.top_k),
            position_candidates(auxiliary, self.auxiliary_tokenizer.all_special_ids, search.top_k),
            master_pos, auxiliary_pos, regions,
            tuple(invalid.nonzero().flatten().tolist()),
            region_boundaries(
                canvas, prompt_lens, max_new_tokens, views, regions,
                self.master_tokenizer.mask_token_id, self.auxiliary_tokenizer.mask_token_id,
            ),
        )

    @torch.no_grad()
    @timer()
    def _forward_aligned_probabilities(
        self,
        canvas: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lens: Sequence[int],
        auxiliary_prompts: Sequence[torch.Tensor],
        max_new_tokens: int,
        *,
        auxiliary_run_caches: Sequence[CanvasRunCache] | None = None,
        canvas_executor: Executor | None = None,
        projection_range: range,
        temperature_master: float,
        temperature_auxiliary: float,
        fusion_device: torch.device,
        trace_callback: Callable[[str, dict], None] | None = None,
        trace_step: tuple[int, int] | None = None,
        focused_trace: tuple[int, dict[str, torch.Tensor]] | None = None,
        trace_distributions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        master_logits, auxiliary_logits, views = self._forward_native_logits(
            canvas, attention_mask, prompt_lens, auxiliary_prompts, max_new_tokens,
            projection_range, auxiliary_run_caches, canvas_executor,
        )

        with timer("ctca.forward.master_probabilities"):
            active_mask = generation_mask(
                canvas, prompt_lens, projection_range, self.master_tokenizer.mask_token_id
            )
            master_probabilities = self._model_probabilities(
                master_logits[active_mask.to(self.master_device)].to(fusion_device),
                self.master_tokenizer,
                temperature_master,
            )
        master_offsets = tuple((float(i), float(i + 1)) for i in projection_range)
        with timer("ctca.forward.project_auxiliary"):
            spatial_by_sample = []
            for sample_index, (prompt_len, view) in enumerate(zip(prompt_lens, views)):
                local_active = active_mask[
                    sample_index,
                    prompt_len + projection_range.start : prompt_len + projection_range.stop,
                ]
                generated_logits = auxiliary_logits[sample_index, view.generation_slice]
                auxiliary_probabilities = self._model_probabilities(
                    generated_logits.to(fusion_device),
                    self.auxiliary_tokenizer,
                    temperature_auxiliary,
                )
                spatial = self.aligner.spatial_warp_model_probabilities(
                    self._aligner_auxiliary_id,
                    auxiliary_probabilities,
                    view.offsets,
                    master_offsets,
                    overlap_matrix=view.overlap_matrix,
                )
                spatial_by_sample.append(spatial[local_active.to(fusion_device)])

            spatial_auxiliary = torch.cat(spatial_by_sample, dim=0)
            active_positions = active_mask.nonzero(as_tuple=False)
            # Count consecutive masks before the next committed slot or generation end.
            generation_masks = generation_mask(
                canvas,
                prompt_lens,
                range(max_new_tokens),
                self.master_tokenizer.mask_token_id,
            )
            columns = torch.arange(canvas.shape[1], device=canvas.device)
            blocked = torch.where(generation_masks, canvas.shape[1], columns)
            next_blocked = blocked.flip(1).cummin(dim=1).values.flip(1)
            masked_slots_to_right = next_blocked[active_mask] - active_positions[:, 1] - 1
            projection_trace = None
            if focused_trace is not None:
                sample_index, projection_trace = focused_trace
                rows = (active_positions[:, 0] == sample_index).nonzero(as_tuple=True)[0]
                projection_trace["rows"] = rows.to(fusion_device)
                projection_trace["masked_slots_to_right"] = masked_slots_to_right[
                    rows
                ].to(fusion_device)
                if trace_distributions:
                    projection_trace["spatial_auxiliary"] = spatial_auxiliary.index_select(
                        0, projection_trace["rows"]
                    )
            projected_auxiliary = self.aligner.project_spatial_probabilities(
                self._aligner_auxiliary_id,
                spatial_auxiliary,
                masked_slots_to_right=masked_slots_to_right,
                projection_trace=projection_trace,
            )
            if (projected_auxiliary.sum(dim=-1) <= 0).any():
                raise ValueError("CTCA projection produced an empty active distribution")
        if trace_callback is not None:
            trace_callback(
                "forward",
                {
                    "step": trace_step,
                    "canvas": canvas.detach().cpu(),
                    "prompt_lens": tuple(prompt_lens),
                    "active_positions": active_positions.detach().cpu(),
                    "masked_slots_to_right": masked_slots_to_right.cpu(),
                    "master_logits": master_logits.detach().cpu(),
                    "auxiliary_logits": auxiliary_logits.detach().cpu(),
                    "active_mask": active_mask.detach().cpu(),
                    "views": views,
                    "master_offsets": master_offsets,
                },
            )
        if master_probabilities.shape != projected_auxiliary.shape:
            raise ValueError(
                "CTCA projection did not align active probability shapes: "
                f"{tuple(master_probabilities.shape)} != "
                f"{tuple(projected_auxiliary.shape)}"
            )
        return master_probabilities, projected_auxiliary, active_positions

    @torch.no_grad()
    def sample(
        self,
        inputs: list[torch.Tensor | list],
        *,
        auxiliary_inputs: list[torch.Tensor | list] | None = None,
        max_new_tokens: int,
        steps: int,
        block_size: int,
        temperature: float = 0.0,
        remasking: str = "low_confidence",
        stochastic_transfer: bool = False,
        capture_logits: bool = False,
        baseline_model: str = "a",
        selection_mode: str = "tse",
        alpha: float = 0.5,
        temperature_a: float = 1.0,
        temperature_b: float = 1.0,
        epsilon: float = 1e-9,
        fusion_device: str | None = None,
        weighting_mode: str = "static",
        weight_temperature: float = 1.0,
        normalize_entropy: bool = True,
        ctca_experiment: str = "original",
        trace_callback: Callable[[str, dict], None] | None = None,
        trace_sample_index: int | None = None,
        trace_distributions: bool = False,
        begin_suppress_tokens: list[int] | None = None,
    ) -> torch.Tensor:
        """Generate on the master grid while projecting the auxiliary model."""
        if not inputs:
            raise ValueError("CTCATSESampler.sample requires at least one input")
        if steps < 1 or block_size < 1 or max_new_tokens < 1:
            raise ValueError("steps, block_size, and max_new_tokens must be positive")
        if baseline_model not in {"a", "b"}:
            raise ValueError("baseline_model must be 'a' or 'b'")
        if selection_mode not in {"baseline", "tse"}:
            raise ValueError("selection_mode must be 'baseline' or 'tse'")
        if remasking not in {"low_confidence", "random"}:
            raise ValueError(f"Unsupported remasking strategy: {remasking}")
        if weighting_mode not in {"static", "online_entropy", "per_token_margin"}:
            raise ValueError(
                "weighting_mode must be 'static', 'online_entropy', "
                "or 'per_token_margin'"
            )
        span_mode = self.alignment != "legacy"
        if ctca_experiment not in {"original", "stable3", "entropy"}:
            raise ValueError(f"Unknown CTCA experiment: {ctca_experiment}")
        if ctca_experiment != "original" and (
            span_mode or selection_mode != "tse" or weighting_mode != "static"
        ):
            raise ValueError("CTCA experiments require legacy static TSE projection")
        if span_mode:
            validate_span_sampling(
                selection_mode=selection_mode, weighting_mode=weighting_mode,
                temperature=temperature, remasking=remasking, stochastic_transfer=stochastic_transfer,
                capture_logits=capture_logits, trace_distributions=trace_distributions, alpha=alpha,
            )
        if trace_sample_index is not None and (
            trace_callback is None
            or selection_mode != "tse"
            or not 0 <= trace_sample_index < len(inputs)
        ):
            raise ValueError("Commit tracing needs a callback and a valid TSE batch index")
        if trace_distributions and trace_sample_index is None:
            raise ValueError("Full distributions require a trace batch index")
        full_trace_callback = trace_callback if trace_sample_index is None else None

        with timer("ctca.sample.prepare_prompts"):
            prompts = [
                torch.as_tensor(
                    prompt, dtype=torch.long, device=self.master_device
                ).flatten()
                for prompt in inputs
            ]
            if auxiliary_inputs is None:
                auxiliary_prompts = [
                    self._derive_auxiliary_prompt(prompt.cpu()) for prompt in prompts
                ]
            else:
                if len(auxiliary_inputs) != len(prompts):
                    raise ValueError("auxiliary_inputs must align with inputs")
                auxiliary_prompts = [
                    torch.as_tensor(prompt, dtype=torch.long).flatten()
                    for prompt in auxiliary_inputs
                ]

        with timer("ctca.sample.initialize_canvas"):
            mask_id = self.master_tokenizer.mask_token_id
            master_pad_id = self.master_tokenizer.pad_token_id
            if master_pad_id is None:
                master_pad_id = self.master_tokenizer.eos_token_id
            canvas, attention_mask, prompt_lens = initialize_canvas(
                prompts, max_new_tokens, mask_id, master_pad_id
            )
        if full_trace_callback is not None:
            full_trace_callback(
                "canvas",
                {
                    "phase": "initial",
                    "canvas": canvas.detach().cpu(),
                    "prompt_lens": tuple(prompt_lens),
                    "auxiliary_prompts": tuple(
                        prompt.detach().cpu() for prompt in auxiliary_prompts
                    ),
                },
            )

        target_device = torch.device(fusion_device or self.fusion_device)
        temperature_master = temperature_a if self.master_id == "a" else temperature_b
        temperature_auxiliary = temperature_b if self.auxiliary_id == "b" else temperature_a
        master_static_weight = alpha if self.master_id == "a" else 1 - alpha
        self.last_aligned_probabilities = []
        auxiliary_run_caches: list[CanvasRunCache] = [{} for _ in prompts]
        num_blocks = math.ceil(max_new_tokens / block_size)
        steps_per_block = math.ceil(steps / num_blocks)
        canvas_worker_count = self._canvas_worker_count(len(prompts))
        executor_context = (
            ThreadPoolExecutor(max_workers=canvas_worker_count)
            if canvas_worker_count > 1
            else nullcontext()
        )
        stable = _StablePredictions(canvas) if ctca_experiment == "stable3" else None
        self.last_entropy_metrics = {}
        if ctca_experiment == "entropy":
            gated = torch.zeros_like(canvas, dtype=torch.bool)
            gated_commits = canvas.new_zeros(())
            total_commits = 0
        self.last_steps = 0
        self.last_extra_commits = 0
        all_slots = range(max_new_tokens)
        with executor_context as canvas_executor:
            for block_index, start in enumerate(range(0, max_new_tokens, block_size)):
                block = range(start, min(start + block_size, max_new_tokens))
                with timer("ctca.sample.transfer_schedule"):
                    eligible = generation_mask(canvas, prompt_lens, block, mask_id)
                    transfer_counts = get_num_transfer_tokens(
                        eligible,
                        steps_per_block,
                        self.scheduler,
                        stochastic=stochastic_transfer,
                    )
                    # The scheduler compacts empty steps and pads shorter batch items.
                    if transfer_counts.shape[1] > steps_per_block:
                        raise ValueError("Transfer schedule exceeds the block step budget")
                    validate_schedule(transfer_counts, eligible.sum(dim=1))
                projection_range = all_slots if weighting_mode == "online_entropy" else block

                for step_index, counts in enumerate(transfer_counts.unbind(dim=1)):
                    if stable is not None:
                        remaining = generation_mask(canvas, prompt_lens, block, mask_id).sum(1)
                        if not remaining.any():
                            break
                        counts = torch.minimum(counts, remaining.to(counts.device))
                    self.last_steps += 1
                    projection_trace = None
                    if span_mode:
                        rows = self._forward_native_rows(
                            canvas, attention_mask, prompt_lens, auxiliary_prompts, max_new_tokens,
                            block=block, search=self.span_search,
                            temperature_master=temperature_master,
                            temperature_auxiliary=temperature_auxiliary,
                            fusion_device=target_device, auxiliary_run_caches=auxiliary_run_caches,
                            canvas_executor=canvas_executor,
                        )
                        active_positions = rows.master_positions
                        with timer("ctca.span.discover"):
                            candidates = discover_candidates(
                                rows, self.master_tokenizer, self.auxiliary_tokenizer, self.span_search
                            )
                        with timer("ctca.span.align"):
                            alignments = align_regions(
                                candidates, self.span_search, greedy=self.alignment in {"c1", "c2"},
                            )
                        with timer("ctca.span.fuse"):
                            fused, evidence = fuse_spans(
                                rows, alignments, 1 - master_static_weight,
                                coverage_weighted=self.alignment == "c4",
                            )
                            scores, predicted_tokens = fused_confidence(fused, begin_suppress_tokens)
                    else:
                        projection_trace = {} if trace_sample_index is not None else None
                        master_probabilities, auxiliary_probabilities, active_positions = (
                            self._forward_aligned_probabilities(
                                canvas,
                                attention_mask,
                                prompt_lens,
                                auxiliary_prompts,
                                max_new_tokens,
                                auxiliary_run_caches=auxiliary_run_caches,
                                canvas_executor=canvas_executor,
                                projection_range=projection_range,
                                temperature_master=temperature_master,
                                temperature_auxiliary=temperature_auxiliary,
                                fusion_device=target_device,
                                trace_callback=full_trace_callback,
                                trace_step=(block_index, step_index),
                                focused_trace=(
                                    (trace_sample_index, projection_trace)
                                    if projection_trace is not None
                                    else None
                                ),
                                trace_distributions=trace_distributions,
                            )
                        )
                        if capture_logits:
                            self.last_aligned_probabilities.append(
                                (
                                    active_positions.cpu(),
                                    master_probabilities.detach().cpu(),
                                    auxiliary_probabilities.detach().cpu(),
                                )
                            )

                        with timer("ctca.sample.score_candidates"):
                            if selection_mode == "tse":
                                weights_master = pairwise_weights(
                                    master_probabilities,
                                    auxiliary_probabilities,
                                    mode=weighting_mode,
                                    alpha=master_static_weight,
                                    weight_temperature=weight_temperature,
                                    epsilon=epsilon,
                                    normalize_entropy=normalize_entropy,
                                )
                                if ctca_experiment == "entropy":
                                    high = _high_entropy_rows(
                                        master_probabilities, active_positions, len(prompts), epsilon
                                    )
                                    weights_master = weights_master.masked_fill(~high, 1.0)
                                    fused = master_probabilities.clone()
                                    fused[high] = fuse_probabilities(
                                        master_probabilities[high], auxiliary_probabilities[high],
                                        weights_master[high],
                                    )
                                else:
                                    fused = fuse_probabilities(
                                        master_probabilities, auxiliary_probabilities, weights_master
                                    )
                                scores, predicted_tokens = fused_confidence(
                                    fused, begin_suppress_tokens
                                )
                                if full_trace_callback is not None:
                                    consensus = distribution_consensus(
                                        scores,
                                        master_probabilities,
                                        auxiliary_probabilities,
                                        weights_master,
                                        epsilon,
                                    )
                            else:
                                selected_probabilities = (
                                    master_probabilities
                                    if baseline_model == self.master_id
                                    else auxiliary_probabilities
                                )
                                scores, predicted_tokens = baseline_candidates(
                                    selected_probabilities,
                                    temperature,
                                    remasking,
                                    begin_suppress_tokens,
                                )

                        if full_trace_callback is not None:
                            full_trace_callback(
                                "fusion",
                                {
                                    "step": (block_index, step_index),
                                    "active_positions": active_positions.detach().cpu(),
                                    "predicted_tokens": predicted_tokens.detach().cpu(),
                                    "scores": scores.detach().cpu(),
                                    "consensus_scores": (
                                        consensus.detach().cpu()
                                        if selection_mode == "tse"
                                        else None
                                    ),
                                    "master_probabilities": master_probabilities.detach().cpu(),
                                    "auxiliary_probabilities": (
                                        auxiliary_probabilities.detach().cpu()
                                    ),
                                    "fused_probabilities": (
                                        fused.detach().cpu()
                                        if selection_mode == "tse"
                                        else None
                                    ),
                                    "weights_a": (
                                        weights_master.detach().cpu()
                                        if selection_mode == "tse"
                                        else None
                                    ),
                                },
                            )

                    with timer("ctca.sample.select_and_commit"):
                        in_block = generation_mask(canvas, prompt_lens, block, mask_id)[
                            active_positions[:, 0], active_positions[:, 1]
                        ]
                        selected_positions, selected_tokens = select_positions(
                            scores.to(self.master_device)[in_block],
                            predicted_tokens.to(self.master_device)[in_block],
                            active_positions[in_block],
                            counts,
                        )
                        if ctca_experiment == "entropy":
                            # Refresh every active slot before looking up this step's winners.
                            gated[tuple(active_positions.T)] = high.to(canvas.device)
                            gated_commits += gated[tuple(selected_positions.T)].sum()
                            total_commits += len(selected_tokens)
                        if stable is not None:
                            extra_positions, extra_tokens = stable.extra_commits(
                                active_positions, predicted_tokens.to(self.master_device),
                                selected_positions,
                            )
                            self.last_extra_commits += len(extra_tokens)
                            selected_positions = torch.cat((selected_positions, extra_positions))
                            selected_tokens = torch.cat((selected_tokens, extra_tokens))
                        canvas = commit_tokens(canvas, selected_positions, selected_tokens)
                    if span_mode and trace_callback is not None:
                        master_scores, master_tokens = fused_confidence(
                            rows.master, begin_suppress_tokens
                        )
                        master_positions, master_commits = select_positions(
                            master_scores.to(self.master_device), master_tokens.to(self.master_device),
                            active_positions, counts,
                        )
                        _emit_span_trace(
                            trace_callback, trace_sample_index, block_index, step_index,
                            prompt_lens, rows, candidates, alignments, evidence,
                            counts, selected_positions, selected_tokens,
                            master_positions, master_commits, master_tokens, predicted_tokens,
                            master_scores, scores,
                        )
                    if projection_trace is not None:
                        traced_rows = projection_trace["rows"]
                        sample_commits = selected_positions[:, 0] == trace_sample_index
                        positions = selected_positions[sample_commits, 1]
                        token_ids = selected_tokens[sample_commits].to(target_device)
                        traced_positions = active_positions[
                            traced_rows.to(self.master_device), 1
                        ]
                        local_rows = torch.searchsorted(
                            traced_positions.contiguous(), positions
                        ).to(target_device)
                        rows = traced_rows[local_rows]
                        row_mass = projection_trace["row_mass"][local_rows]
                        scale = torch.where(row_mass > 1e-9, row_mass, 1.0)
                        values = {
                            "masked_slots_to_right": projection_trace[
                                "masked_slots_to_right"
                            ][local_rows].tolist(),
                            "master_probability": master_probabilities[rows, token_ids].tolist(),
                            "projected_auxiliary_probability": auxiliary_probabilities[
                                rows, token_ids
                            ].tolist(),
                            "fused_probability": fused[rows, token_ids].tolist(),
                            "master_weight": weights_master[rows].tolist(),
                        }
                        routes = ("exact_match", "lossless_multi_token", "relative_anchor")
                        projection = {
                            route: (projection_trace[route][local_rows, token_ids] / scale).tolist()
                            for route in routes
                        }
                        generation_positions = positions - prompt_lens[trace_sample_index]
                        commits = [
                            {
                                "position": position,
                                "token_id": token_id,
                                "token": self.master_tokenizer.decode(
                                    [token_id],
                                    skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False,
                                ),
                                **{key: column[index] for key, column in values.items()},
                                "projection": {
                                    route: column[index] for route, column in projection.items()
                                },
                            }
                            for index, (position, token_id) in enumerate(
                                zip(generation_positions.tolist(), token_ids.tolist())
                            )
                        ]
                        event = {
                            "block": block_index,
                            "step_in_block": step_index,
                            "commits": commits,
                        }
                        if trace_distributions:
                            event["distribution_positions"] = (
                                traced_positions - prompt_lens[trace_sample_index]
                            ).tolist()
                            event["distributions"] = (
                                master_probabilities.index_select(0, traced_rows).cpu(),
                                projection_trace["spatial_auxiliary"].cpu(),
                                auxiliary_probabilities.index_select(0, traced_rows).cpu(),
                            )
                        trace_callback("commit", event)
                    if full_trace_callback is not None:
                        full_trace_callback(
                            "canvas",
                            {
                                "phase": "next",
                                "step": (block_index, step_index),
                                "canvas": canvas.detach().cpu(),
                                "prompt_lens": tuple(prompt_lens),
                                "auxiliary_prompts": tuple(
                                    prompt.detach().cpu() for prompt in auxiliary_prompts
                                ),
                            },
                        )

        if ctca_experiment == "entropy":
            count = gated_commits.item()
            self.last_entropy_metrics = {
                "entropy_gated_commits": count,
                "total_commits": total_commits,
                "entropy_gated_commit_pct": 100 * count / total_commits,
            }
        return canvas


def _emit_span_trace(
    callback, sample_index, block, step, prompt_lens, rows, candidates, alignments,
    evidence, counts, positions, tokens,
    master_positions, master_commits, master_tokens, fused_tokens,
    master_scores, fused_scores,
):
    active = rows.master_positions.tolist()
    invalid = set(rows.invalid_auxiliary_rows)
    selected = list(zip(positions.tolist(), tokens.tolist()))
    selected_master = list(zip(master_positions.tolist(), master_commits.tolist()))
    changed = (master_tokens != fused_tokens).tolist()
    master_scores = master_scores.tolist()
    fused_scores = fused_scores.tolist()
    decisions = {(item.region.rows.start, item.edge.master_start): item for item in evidence}
    for sample in range(len(prompt_lens)) if sample_index is None else (sample_index,):
        prompt = prompt_lens[sample]
        regions = []
        for candidate, (region, alignment) in zip(candidates, alignments):
            if region.sample != sample:
                continue
            matches = []
            gaps = []
            for move in alignment.steps:
                if move.match is None:
                    gaps.append({"start": move.start, "end": move.end})
                    continue
                edge = move.match.edge
                diagnostic = decisions[region.rows.start, edge.master_start]
                matches.append({
                    "start": move.start, "end": move.end,
                    "texts": [match.text.decode("utf-8") for match in edge.matches],
                    "master_coverage": diagnostic.master_coverage,
                    "auxiliary_coverage": diagnostic.auxiliary_coverage,
                    "auxiliary_weight": diagnostic.auxiliary_weight,
                    "reason": diagnostic.reason,
                })
            regions.append({
                "master_start": region.master_start, "auxiliary_start": region.auxiliary_start,
                "matches": matches, "gaps": gaps, "ambiguous": alignment.ambiguous,
                "fallback_reason": alignment.fallback_reason,
                "candidate_edges": len(candidate.edges),
                "length_rejections": candidate.length_rejections,
            })
        callback("span_commit", {
            "sample": sample, "block": block, "step_in_block": step,
            "scheduled": int(counts[sample]),
            "active_positions": [column - prompt for batch, column in active if batch == sample],
            "master_scores": [score for (batch, _), score in zip(active, master_scores) if batch == sample],
            "fused_scores": [score for (batch, _), score in zip(active, fused_scores) if batch == sample],
            "changed_top1_positions": [
                column - prompt for (batch, column), differs in zip(active, changed)
                if batch == sample and differs
            ],
            "invalid_auxiliary_positions": [
                column - prompt for row, (batch, column) in enumerate(active)
                if batch == sample and row in invalid
            ],
            "regions": regions,
            "commits": [{"position": column - prompt, "token_id": token}
                        for (batch, column), token in selected if batch == sample],
            "master_only_commits": [{"position": column - prompt, "token_id": token}
                                    for (batch, column), token in selected_master if batch == sample],
        })


def _checkpoint_cache_id(model: torch.nn.Module, checkpoint: str | None) -> str | None:
    """Use disk projection tables only for revision-identified Hub checkpoints."""
    config = getattr(model, "config", None)
    loaded_from = getattr(config, "_name_or_path", None)
    checkpoint = checkpoint or loaded_from
    revision = getattr(config, "_commit_hash", None)
    if not checkpoint or not revision:
        return None
    if any(
        path and Path(path).expanduser().exists() for path in (checkpoint, loaded_from)
    ):
        return None
    return f"{checkpoint}@{revision}"
