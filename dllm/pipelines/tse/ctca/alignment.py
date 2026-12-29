"""Align SA-CTCA regions. Run python -m pytest scripts/tests/test_ctca_alignment.py."""

import math
from collections import defaultdict
from dataclasses import dataclass

from .candidates import RegionCandidates, SpanEdge
from .native import MaskRegion, SpanSearchConfig

Position = tuple[int, int]


@dataclass(frozen=True)
class ScoredEdge:
    edge: SpanEdge
    reward: float

    @property
    def start(self) -> Position:
        return self.edge.master_start, self.edge.auxiliary_start

    @property
    def end(self) -> Position:
        j, i = self.start
        return j + self.edge.master_length, i + self.edge.auxiliary_length


@dataclass(frozen=True)
class AlignmentStep:
    start: Position
    end: Position
    match: ScoredEdge | None = None


@dataclass(frozen=True)
class Alignment:
    steps: tuple[AlignmentStep, ...]
    score: float
    ambiguous: bool = False
    fallback_reason: str | None = None

    @property
    def matches(self) -> tuple[SpanEdge, ...]:
        return tuple(step.match.edge for step in self.steps if step.match is not None)


@dataclass(frozen=True)
class _State:
    score: float
    zero_reward_matches: int
    previous: AlignmentStep | None
    ambiguous: bool = False


def score_edge(edge: SpanEdge, config: SpanSearchConfig) -> ScoredEdge | None:
    """Rank shared-text pairs using geometric means within each span."""
    r, s = edge.master_length, edge.auxiliary_length
    if not (1 <= r <= config.max_length and 1 <= s <= config.max_length):
        return None
    best = -math.inf
    for match in edge.matches:
        master = max((span.log_probability for span in match.master), default=-math.inf)
        auxiliary = max((span.log_probability for span in match.auxiliary), default=-math.inf)
        best = max(best, (master / r + auxiliary / s) / 2)
    if not math.isfinite(best):
        return None
    confidence = math.exp(best)
    if confidence < config.threshold:
        return None
    reward = (r + s) * (confidence - config.threshold)
    reward -= config.shift_penalty * abs(edge.master_start - edge.auxiliary_start)
    return ScoredEdge(edge, reward)


def _legal_edges(n: int, h: int, edges):
    for scored in edges:
        j, i = scored.start
        end_j, end_i = scored.end
        if 0 <= j < end_j <= n and 0 <= i < end_i <= h and math.isfinite(scored.reward):
            yield scored


def _gap_steps(start: Position, end: Position):
    j, i = start
    while j < end[0]:
        yield AlignmentStep((j, i), (j + 1, i))
        j += 1
    while i < end[1]:
        yield AlignmentStep((j, i), (j, i + 1))
        i += 1


def solve_alignment(
    n: int,
    h: int,
    edges: tuple[ScoredEdge, ...],
    *,
    band: int | None,
    master_gap: float = 0.0,
    auxiliary_gap: float = 0.0,
) -> Alignment:
    """Find a highest-scoring monotonic path using banded DP and traceback."""
    if n < 0 or h < 0 or (band is not None and band < 0):
        raise ValueError("Invalid alignment dimensions or band")

    outgoing = defaultdict(list)
    for scored in sorted(_legal_edges(n, h, edges), key=lambda item: (item.start, item.end)):
        outgoing[scored.start].append(scored)
    states = {(0, 0): _State(0.0, 0, None)}

    def relax(step, reward):
        if band is not None and abs(step.end[0] - step.end[1]) > band:
            return
        parent = states[step.start]
        score = parent.score + reward
        zero_matches = parent.zero_reward_matches + (step.match is not None and reward == 0)
        previous = states.get(step.end)
        if previous is None or score > previous.score:
            states[step.end] = _State(score, zero_matches, step, parent.ambiguous)
        elif score == previous.score:
            # Prefer fewer zero-reward matches, then the first arrival in grid order.
            if zero_matches < previous.zero_reward_matches:
                states[step.end] = _State(score, zero_matches, step, True)
            elif not previous.ambiguous:
                states[step.end] = _State(
                    score, previous.zero_reward_matches, previous.previous, True
                )

    for j in range(n + 1):
        start = 0 if band is None else max(0, j - band)
        stop = h if band is None else min(h, j + band)
        for i in range(start, stop + 1):
            point = (j, i)
            if point not in states:
                continue
            if j < n:
                relax(AlignmentStep(point, (j + 1, i)), -master_gap)
            if i < h:
                relax(AlignmentStep(point, (j, i + 1)), -auxiliary_gap)
            for scored in outgoing.get(point, ()):
                relax(AlignmentStep(point, scored.end, scored), scored.reward)

    terminal = states.get((n, h))
    if terminal is None:
        return Alignment(
            tuple(_gap_steps((0, 0), (n, h))),
            -(n * master_gap + h * auxiliary_gap),
            fallback_reason="band_unreachable",
        )
    path = []
    position = (n, h)
    while position != (0, 0):
        step = states[position].previous
        path.append(step)
        position = step.start
    return Alignment(tuple(reversed(path)), terminal.score, terminal.ambiguous)


def solve_same_start_greedy(
    n: int,
    h: int,
    edges: tuple[ScoredEdge, ...],
    *,
    master_gap: float = 0.0,
    auxiliary_gap: float = 0.0,
) -> Alignment:
    """Select same-start edges in reward order for the C2 control."""
    occupied_master = set()
    occupied_auxiliary = set()
    chosen = []
    same_start = (item for item in _legal_edges(n, h, edges) if item.start[0] == item.start[1])
    for item in sorted(same_start, key=lambda item: (-item.reward, item.start, item.end)):
        master_slots = range(item.start[0], item.end[0])
        auxiliary_slots = range(item.start[1], item.end[1])
        gain = item.reward + len(master_slots) * master_gap + len(auxiliary_slots) * auxiliary_gap
        if (
            gain <= 0
            or occupied_master.intersection(master_slots)
            or occupied_auxiliary.intersection(auxiliary_slots)
        ):
            continue
        occupied_master.update(master_slots)
        occupied_auxiliary.update(auxiliary_slots)
        chosen.append(item)

    path = []
    cursor = (0, 0)
    for item in sorted(chosen, key=lambda item: item.start):
        path.extend(_gap_steps(cursor, item.start))
        path.append(AlignmentStep(item.start, item.end, item))
        cursor = item.end
    path.extend(_gap_steps(cursor, (n, h)))
    score = sum(item.reward for item in chosen)
    score -= (n - len(occupied_master)) * master_gap + (h - len(occupied_auxiliary)) * auxiliary_gap
    return Alignment(tuple(path), score)


def align_regions(
    candidates: tuple[RegionCandidates, ...],
    config: SpanSearchConfig = SpanSearchConfig(),
    *,
    greedy: bool = False,
) -> tuple[tuple[MaskRegion, Alignment], ...]:
    """Solve each eligible region independently and retain its packed row mapping."""
    result = []
    for region_candidates in candidates:
        region = region_candidates.region
        size = region.rows.stop - region.rows.start
        scored = tuple(
            weighted for edge in region_candidates.edges
            if (weighted := score_edge(edge, config)) is not None
        )
        if greedy:
            alignment = solve_same_start_greedy(
                size, size, scored, master_gap=config.master_gap, auxiliary_gap=config.auxiliary_gap
            )
        else:
            alignment = solve_alignment(
                size, size, scored, band=config.band,
                master_gap=config.master_gap, auxiliary_gap=config.auxiliary_gap,
            )
        result.append((region, alignment))
    return tuple(result)
