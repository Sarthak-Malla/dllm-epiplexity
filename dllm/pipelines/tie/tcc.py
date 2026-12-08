"""Run normalized TCC checks with pytest scripts/tests/test_tcc.py."""

from dataclasses import dataclass

import torch


@dataclass
class TrajectoryScore:
    inherited_tcc: float = 0.0
    inherited_observations: int = 0
    interval_tcc: float = 0.0
    interval_observations: int = 0
    previous: torch.Tensor | None = None
    last_top1: float | None = None

    @property
    def total(self):
        return self.inherited_tcc + self.interval_tcc

    @property
    def observations(self):
        return self.inherited_observations + self.interval_observations

    def observe(self, logits, masked, eos_id, limit=None):
        top_logits, top_ids = logits.max(dim=-1)
        eligible = masked & (top_ids != eos_id)
        if limit is not None:
            eligible &= eligible.cumsum(0) <= limit
        count = int(eligible.sum())
        if count:
            selected = logits[eligible].float()
            confidence = (top_logits[eligible].float() - selected.logsumexp(-1)).exp()
            self.last_top1 = float(confidence.mean())
            if self.previous is not None:
                changes = (eligible & (top_ids != self.previous)).sum()
                self.interval_tcc += int(changes) / count
                self.interval_observations += 1
        self.previous = top_ids

    def next_interval(self):
        return TrajectoryScore(
            inherited_tcc=self.total,
            inherited_observations=self.observations,
            last_top1=self.last_top1,
        )
