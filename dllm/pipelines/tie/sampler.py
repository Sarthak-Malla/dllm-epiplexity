"""Run TIE-TCC through python -m dllm.pipelines.tie.eval --help."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

from .adapter import DELIMITER, DiffusionModelAdapter
from .canvas import Canvas
from .relay import relay_canvas
from .tcc import TrajectoryScore


@dataclass(frozen=True)
class TIESamplerConfig:
    generation_length: int = 256
    answer_slots: int = 16
    block_size: int = 16
    interval: int | None = 16
    delimiter: str = DELIMITER
    answer_scoring_limit: int | None = None
    tokens_per_step: int = 1

    def __post_init__(self):
        if not 0 < self.answer_slots < self.generation_length or self.block_size < 1:
            raise ValueError(
                "Expected positive answer slots and block size within the budget"
            )
        if self.interval is not None and self.interval < 2:
            raise ValueError("TCC needs an interval of at least two steps")
        if self.answer_scoring_limit is not None and self.answer_scoring_limit < 1:
            raise ValueError("The answer scoring limit must be positive")
        if self.tokens_per_step != 1:
            raise ValueError("TIE-TCC commits exactly one token per denoising step")

    @classmethod
    def for_code(cls, **kwargs):
        """Use a Python fence and score the first eight eligible answer slots."""
        return cls(delimiter="\n```python\n", answer_scoring_limit=8, **kwargs)


@dataclass
class _Trajectory:
    canvas: Canvas
    remaining: int
    score: TrajectoryScore = field(default_factory=TrajectoryScore)
    forwards: int = 0


@dataclass(frozen=True)
class Candidate:
    model: str
    reasoning: str
    answer: str
    lineage_tcc: float | None
    observations: int
    last_top1: float | None
    forwards: int


@dataclass(frozen=True)
class RelayEvent:
    step: int
    interval_tcc: tuple[float | None, ...]
    winner: int | None
    canvas_lengths: tuple[int, ...]
    remaining_masks: tuple[int, ...]


@dataclass(frozen=True)
class TIEResult:
    candidates: tuple[Candidate, ...]
    selected_index: int
    relays: tuple[RelayEvent, ...]

    @property
    def selected(self):
        return self.candidates[self.selected_index]


class TIESampler:
    def __init__(
        self,
        adapters: list[DiffusionModelAdapter],
        config: TIESamplerConfig | None = None,
    ):
        if not adapters:
            raise ValueError("TIE requires at least one adapter")
        self.adapters = tuple(adapters)
        self.config = config or TIESamplerConfig()

    @torch.inference_mode()
    def _step(self, adapter, trajectory):
        canvas = trajectory.canvas
        positions = canvas.commitment_positions(adapter.mask_id, self.config.block_size)
        logits = adapter.forward(canvas)
        trajectory.score.observe(
            logits[canvas.answer],
            canvas.ids[canvas.answer] == adapter.mask_id,
            adapter.eos_id,
            limit=self.config.answer_scoring_limit,
        )
        active = logits[positions].float()
        normalizer = active.logsumexp(-1)
        if adapter.commit_suppressed_ids:
            active[:, adapter.commit_suppressed_ids] = -torch.inf
        values, tokens = active.max(dim=-1)
        confidence = values - normalizer
        best = confidence.argmax()
        if not bool(torch.isfinite(confidence[best])):
            raise ValueError(f"{adapter.name} has no finite commitment prediction")
        canvas.ids[positions[best]] = tokens[best]
        trajectory.remaining -= 1
        trajectory.forwards += 1

    def _relay(self, trajectories, step):
        scores = tuple(
            t.score.interval_tcc if t.score.interval_observations else None
            for t in trajectories
        )
        rankable = [i for i, score in enumerate(scores) if score is not None]
        winner = min(rankable, key=scores.__getitem__) if rankable else None
        if winner is None:
            for trajectory in trajectories:
                trajectory.score = trajectory.score.next_interval()
        else:
            source = self.adapters[winner]
            leader = trajectories[winner]
            try:
                canvases = [
                    relay_canvas(leader.canvas, source, trajectory.canvas, target)
                    for trajectory, target in zip(trajectories, self.adapters)
                ]
            except ValueError as error:
                raise ValueError(
                    f"TIE relay at step {step} from {source.name}: {error}"
                ) from error
            history = leader.score.total, leader.score.observations
            for trajectory, canvas in zip(trajectories, canvases):
                trajectory.canvas = canvas
                trajectory.remaining = leader.remaining
                trajectory.score = TrajectoryScore(*history)
        return RelayEvent(
            step,
            scores,
            winner,
            tuple(t.canvas.ids.numel() for t in trajectories),
            tuple(t.remaining for t in trajectories),
        )

    def generate(self, prompt: str) -> TIEResult:
        config = self.config
        trajectories = []
        for adapter in self.adapters:
            canvas = adapter.initialize_canvas(
                prompt, config.generation_length, config.answer_slots, config.delimiter
            )
            remaining = int((canvas.ids[canvas.reasoning] == adapter.mask_id).sum())
            remaining += int((canvas.ids[canvas.answer] == adapter.mask_id).sum())
            trajectories.append(_Trajectory(canvas, remaining))
        devices = {adapter.device for adapter in self.adapters}
        parallel = len(devices) == len(self.adapters) > 1 and all(
            device.type == "cuda" for device in devices
        )
        interval = config.interval if len(trajectories) > 1 else None
        relays = []
        step = 0
        executor = ThreadPoolExecutor(len(trajectories)) if parallel else nullcontext()
        with executor as pool:
            while any(t.remaining for t in trajectories):
                active = [
                    (adapter, trajectory)
                    for adapter, trajectory in zip(self.adapters, trajectories)
                    if trajectory.remaining
                ]
                if pool is None:
                    for adapter, trajectory in active:
                        self._step(adapter, trajectory)
                else:
                    futures = [pool.submit(self._step, *args) for args in active]
                    for future in futures:
                        future.result()
                step += 1
                if any(t.remaining == 0 for t in trajectories):
                    interval = None
                if interval is not None and step % interval == 0:
                    relays.append(self._relay(trajectories, step))
        candidates = tuple(
            Candidate(
                adapter.name,
                adapter.decode_region(t.canvas.ids[t.canvas.reasoning]),
                adapter.decode_region(t.canvas.ids[t.canvas.answer]),
                t.score.total if t.score.observations else None,
                t.score.observations,
                t.score.last_top1,
                t.forwards,
            )
            for adapter, t in zip(self.adapters, trajectories)
        )

        def final_key(index):
            candidate = candidates[index]
            return (
                candidate.lineage_tcc if candidate.lineage_tcc is not None else torch.inf,
                -candidate.last_top1 if candidate.last_top1 is not None else torch.inf,
            )

        winner = min(range(len(candidates)), key=final_key)
        return TIEResult(candidates, winner, tuple(relays))
