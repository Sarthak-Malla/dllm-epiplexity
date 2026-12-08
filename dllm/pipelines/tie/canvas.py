"""Run canvas and scheduler checks with pytest scripts/tests/test_canvas.py."""

from dataclasses import dataclass

import torch


@dataclass
class Canvas:
    ids: torch.Tensor
    reasoning: slice
    answer: slice

    @classmethod
    def build(cls, prompt, reasoning, delimiter, answer):
        start = prompt.numel()
        end = start + reasoning.numel()
        answer_start = end + delimiter.numel()
        return cls(
            torch.cat((prompt, reasoning, delimiter, answer)),
            slice(start, end),
            slice(answer_start, answer_start + answer.numel()),
        )

    @property
    def prompt(self):
        return self.ids[: self.reasoning.start]

    @property
    def delimiter(self):
        return self.ids[self.reasoning.stop : self.answer.start]

    def commitment_positions(self, mask_id, block_size):
        for region in (self.reasoning, self.answer):
            masked = torch.where(self.ids[region] == mask_id)[0]
            if masked.numel():
                block = masked[0] // block_size
                return masked[masked // block_size == block] + region.start
        return masked
