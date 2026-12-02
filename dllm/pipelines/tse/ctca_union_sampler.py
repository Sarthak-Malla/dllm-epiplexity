"""Decode on a shared text canvas using top-32 native proposals.

Run the focused tests with:
    python -m pytest /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_union_sampler.py
"""

import heapq
import math
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache

import torch
from torch.nn.utils.rnn import pad_sequence

from dllm.core.schedulers import LinearAlphaScheduler
from dllm.core.samplers.utils import get_num_transfer_tokens

from .fusion import logits_to_probabilities
from .utils import forward_token_logits


TOP_K = 32
MAX_PIECES = 3


class _Control(Enum):
    END = auto()


Text = str | _Control
NativeIds = tuple[int, ...]
TopRow = dict[int, float]


class _Vocabulary:
    def __init__(self, tokenizer, size, device, allow_end):
        self.tokenizer = tokenizer
        self.mask_id = tokenizer.mask_token_id
        self.end_ids = (
            tuple(
                dict.fromkeys(
                    token_id
                    for name in ("eos_token_id", "eot_token_id")
                    if (token_id := getattr(tokenizer, name, None)) is not None
                    and 0 <= token_id < size
                    and token_id != self.mask_id
                )
            )
            if allow_end
            else ()
        )
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = getattr(tokenizer, "eos_token_id", None)
        if self.pad_id is None:
            self.pad_id = self.mask_id
        special_ids = set(getattr(tokenizer, "all_special_ids", ()))
        special_ids.update(
            (self.mask_id, self.pad_id, getattr(tokenizer, "unk_token_id", None))
        )
        self.text_ids = frozenset(
            token_id
            for token_id in tokenizer.get_vocab().values()
            if 0 <= token_id < size and token_id not in special_ids
        )
        eligible = sorted(self.text_ids.union(self.end_ids))
        if not eligible:
            raise ValueError(
                "Union commitment requires at least one native generation token"
            )
        self.allowed = torch.zeros(size, dtype=torch.bool, device=device)
        self.allowed[eligible] = True
        self.top_k = min(TOP_K, len(eligible))
        self.decode = lru_cache(maxsize=32768)(self._decode)
        self.encode = lru_cache(maxsize=32768)(self._encode)

    def _decode(self, ids: NativeIds) -> Text | None:
        if len(ids) == 1 and ids[0] in self.end_ids:
            return _Control.END
        if not self.text_ids.issuperset(ids):
            return None
        try:
            text = self.tokenizer.decode(
                list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        except UnicodeError:
            return None
        return text if text and "\ufffd" not in text else None

    def _encode(self, text: Text) -> NativeIds:
        if text is _Control.END:
            return self.end_ids[:1]
        try:
            ids = tuple(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        except UnicodeError:
            return ()
        return ids if ids and self.decode(ids) == text else ()

    def render(self, prompt, canvas):
        """Retokenize contiguous committed text, keeping one native mask per open slot."""
        ids = list(prompt)
        positions = {}
        run = []
        for slot, value in enumerate([*canvas, None]):
            if isinstance(value, str):
                run.append(value)
                continue
            if run:
                encoded = self.encode("".join(run))
                if not encoded:
                    raise ValueError(
                        "Committed text does not round-trip in a native tokenizer"
                    )
                ids.extend(encoded)
                run.clear()
            if slot == len(canvas):
                break
            if value is _Control.END:
                ids.append(self.end_ids[0])
            else:
                positions[slot] = len(ids)
                ids.append(self.mask_id)
        return ids, positions


def _best_sequences(rows: list[TopRow]):
    """Yield the highest-scoring combinations of sorted native predictions lazily."""
    initial = tuple(0 for _ in rows)
    entries = [tuple(row.items()) for row in rows]

    def item(indices):
        tokens, scores = zip(*(row[index] for row, index in zip(entries, indices)))
        return -(math.prod(scores) ** (1 / len(rows))), indices, tokens

    heap = [item(initial)]
    seen = {initial}
    while heap:
        score, indices, tokens = heapq.heappop(heap)
        yield score, tokens
        for dimension, row in enumerate(entries):
            next_index = indices[dimension] + 1
            if next_index >= len(row):
                continue
            neighbor = (*indices[:dimension], next_index, *indices[dimension + 1 :])
            if neighbor not in seen:
                seen.add(neighbor)
                heapq.heappush(heap, item(neighbor))


def _proposals(vocab: _Vocabulary, rows: dict[int, TopRow], slot: int):
    widths = []
    for offset in range(MAX_PIECES):
        row = rows.get(slot + offset, {})
        if offset:
            row = {
                token: score
                for token, score in row.items()
                if token in vocab.text_ids
                and not (vocab.decode((token,)) or "")[:1].isspace()
            }
        if not row:
            break
        widths.append(row)
    streams = []
    for width in range(1, len(widths) + 1):
        first = widths[0]
        if width > 1:
            first = {
                token: score
                for token, score in first.items()
                if token in vocab.text_ids
            }
        if first:
            streams.append(_best_sequences([first, *widths[1:width]]))
    found = set()
    for _, ids in heapq.merge(*streams):
        text = vocab.decode(ids)
        if text is None or text in found:
            continue
        if len(ids) > 1 and any(char.isspace() for char in text.lstrip()):
            continue
        found.add(text)
        yield text, ids
        if len(found) == TOP_K:
            break


@dataclass(frozen=True)
class _Route:
    text: Text
    ids: tuple[NativeIds, NativeIds]
    blocked_by: tuple[Text, int] | None = None

    @property
    def width(self):
        return max(map(len, self.ids))


def _slot_routes(vocabs, rows, slot):
    routes = set()
    for source in range(2):
        other = 1 - source
        for text, original in _proposals(vocabs[source], rows[source], slot):
            projected = vocabs[other].encode(text)
            if not projected:
                continue
            ids = (original, projected) if source == 0 else (projected, original)
            supported = len(projected) <= MAX_PIECES and all(
                token_id in rows[other].get(slot + offset, {})
                for offset, token_id in enumerate(projected[1:], 1)
            )
            full = _Route(text, ids)
            if supported:
                routes.add(full)
            # Use the receiving model's first piece when the transfer splits, and
            # the proposing model's first piece for a native short sequence.
            split = other if len(projected) > 1 else source
            if len(ids[split]) == 1:
                continue
            prefix = vocabs[split].decode(ids[split][:1])
            if prefix is None:
                continue
            encoded = tuple(vocab.encode(prefix) for vocab in vocabs)
            if not all(encoded):
                continue
            firsts = []
            for model, (vocab, pieces) in enumerate(zip(vocabs, encoded)):
                original_first = vocab.decode(ids[model][:1])
                if original_first == prefix or (
                    len(ids[model]) == 1
                    and isinstance(original_first, str)
                    and original_first.startswith(prefix)
                ):
                    firsts.append(ids[model][:1])
                else:
                    firsts.append(pieces[:1])
            blocker = (full.text, full.width) if supported else None
            routes.add(_Route(prefix, tuple(firsts), blocker))
    if any(route.width == 1 and route.blocked_by is None for route in routes):
        return routes

    # A short sequence can crowd out every single-token proposal. Retain a
    # renderable, reservation-free alternative from the original native top-k.
    for source in range(2):
        other = 1 - source
        for token in rows[source][slot]:
            text = vocabs[source].decode((token,))
            if text is None:
                continue
            projected = vocabs[other].encode(text)
            if len(projected) == 1:
                ids = ((token,), projected) if source == 0 else (projected, (token,))
                routes.add(_Route(text, ids))
                break
    if not any(route.width == 1 and route.blocked_by is None for route in routes):
        # End remains a control candidate when neither shortlist has shared text.
        if all(vocab.end_ids for vocab in vocabs):
            routes.add(
                _Route(_Control.END, tuple(vocab.end_ids[:1] for vocab in vocabs))
            )
    return routes


def _score_routes(vocabs, rows, probabilities, slots):
    routes = {slot: _slot_routes(vocabs, rows, slot) for slot in slots}
    first_probs = []
    for model, model_probs in enumerate(probabilities):
        # Gather off-shortlist first-piece scores in one device operation.
        keys = {
            (slot, route.ids[model][0])
            for slot, options in routes.items()
            for route in options
            if route.ids[model][0] not in rows[model][slot]
        }
        if keys:
            keys = sorted(keys)
            positions = {slot: index for index, slot in enumerate(rows[model])}
            values = model_probs[
                [positions[slot] for slot, _ in keys], [token for _, token in keys]
            ].tolist()
            first_probs.append(dict(zip(keys, values)))
        else:
            first_probs.append({})

    scores = {}
    for slot, options in routes.items():
        evidence = {}
        for route in options:
            support = []
            for model, ids in enumerate(route.ids):
                first = ids[0]
                pieces = [
                    rows[model][slot].get(first, first_probs[model].get((slot, first)))
                ]
                pieces.extend(
                    rows[model][slot + offset][token]
                    for offset, token in enumerate(ids[1:], 1)
                )
                support.append(math.prod(pieces) ** (1 / len(ids)))
            key = (route.text, route.width, route.blocked_by)
            previous = evidence.get(key, (0.0, 0.0))
            evidence[key] = tuple(map(max, zip(previous, support)))
        scores[slot] = [
            (support, text, width, blocker)
            for (text, width, blocker), support in evidence.items()
        ]
    return scores


class CTCAUnionSampler:
    """Fuse text proposals and spend the existing budget in shared slots."""

    def __init__(self, models, tokenizers, devices, *, master_id):
        self.models = tuple(
            model.to(device).eval() for model, device in zip(models, devices)
        )
        self.devices = tuple(map(torch.device, devices))
        self.master_index = 0 if master_id == "a" else 1
        self.master_tokenizer = tokenizers[self.master_index]
        self.auxiliary_tokenizer = tokenizers[1 - self.master_index]
        self.master_device = self.devices[self.master_index]
        allow_end = all(
            any(
                getattr(tokenizer, name, None) is not None
                for name in ("eos_token_id", "eot_token_id")
            )
            for tokenizer in tokenizers
        )
        self.vocabs = tuple(
            _Vocabulary(tokenizer, model.config.vocab_size, device, allow_end)
            for tokenizer, model, device in zip(tokenizers, self.models, self.devices)
        )
        self.limits = tuple(
            min(
                (
                    limit
                    for name in ("max_position_embeddings", "max_sequence_length")
                    if isinstance(limit := getattr(model.config, name, None), int)
                    and limit > 0
                ),
                default=None,
            )
            for model in self.models
        )
        self.scheduler = LinearAlphaScheduler()

    def _native_views(self, prompts, canvas):
        views = tuple(
            vocab.render(prompt, canvas) for vocab, prompt in zip(self.vocabs, prompts)
        )
        for (ids, _), limit in zip(views, self.limits):
            if limit is not None and len(ids) > limit:
                raise ValueError(
                    f"Union native context requires {len(ids)} positions, limit is {limit}"
                )
        return views

    def _predict(self, views, temperatures):
        by_model = []
        for model_index, (model, vocab, device, temperature) in enumerate(
            zip(self.models, self.vocabs, self.devices, temperatures)
        ):
            native = [sample[model_index] for sample in views]
            ids = [torch.tensor(row, dtype=torch.long) for row, _ in native]
            batch = pad_sequence(ids, batch_first=True, padding_value=vocab.pad_id).to(
                device
            )
            attention = pad_sequence(
                [torch.ones_like(row) for row in ids], batch_first=True
            ).to(device)
            logits = forward_token_logits(model, batch, attention)
            samples = []
            for index, (_, positions) in enumerate(native):
                if not positions:
                    samples.append(({}, None))
                    continue
                slots = list(positions)
                probs = logits_to_probabilities(
                    logits[index, list(positions.values())],
                    temperature,
                    allowed_tokens=vocab.allowed,
                )
                values, tokens = probs.topk(vocab.top_k, dim=-1)
                rows = {
                    slot: dict(zip(ids_row, probs_row))
                    for slot, ids_row, probs_row in zip(
                        slots, tokens.tolist(), values.tolist()
                    )
                }
                samples.append((rows, probs))
            del logits
            by_model.append(samples)
        return by_model

    def _select(self, canvas, prompts, scores, count, alpha):
        available = {slot for slot, options in scores.items() if options}
        claimed = set()
        updated = canvas.copy()
        for commits_left in range(count, 0, -1):
            feasibility = {}

            def feasible(slot, text, width):
                key = (slot, text, width)
                if key in feasibility:
                    return feasibility[key]
                borrowed = set(range(slot + 1, slot + width))
                if borrowed & claimed or len(available - borrowed) < commits_left:
                    feasibility[key] = False
                    return False
                trial = updated.copy()
                trial[slot] = text
                try:
                    self._native_views(prompts, trial)
                except ValueError:
                    feasibility[key] = False
                else:
                    feasibility[key] = True
                return feasibility[key]

            evidence = {}
            for slot in sorted(available):
                for support, text, width, blocker in scores[slot]:
                    if blocker is not None and feasible(slot, *blocker):
                        continue
                    key = (slot, text, width)
                    previous = evidence.get(key, (0.0, 0.0))
                    evidence[key] = tuple(map(max, zip(previous, support)))
            ranked = sorted(
                evidence,
                key=lambda item: (
                    -(alpha * evidence[item][0] + (1 - alpha) * evidence[item][1]),
                    item[0],
                    item[2],
                    str(item[1]),
                ),
            )
            for slot, text, width in ranked:
                if not feasible(slot, text, width):
                    continue
                borrowed = set(range(slot + 1, slot + width))
                updated[slot] = text
                claimed.update(borrowed | {slot})
                available.difference_update(borrowed | {slot})
                break
            else:
                raise ValueError(
                    "Union commitment cannot fill the scheduled shared masks with valid text"
                )
        return updated

    @torch.no_grad()
    def sample(
        self,
        inputs,
        *,
        auxiliary_inputs=None,
        max_new_tokens,
        steps,
        block_size,
        stochastic_transfer=False,
        selection_mode="tse",
        remasking="low_confidence",
        weighting_mode="static",
        alpha=0.5,
        temperature_a=1.0,
        temperature_b=1.0,
        capture_logits=False,
        temperature=0.0,
        baseline_model="a",
        epsilon=1e-9,
        fusion_device=None,
        weight_temperature=1.0,
        normalize_entropy=True,
    ) -> list[str]:
        """Generate exact text from the shared slots in each batch sample."""
        if (
            selection_mode != "tse"
            or weighting_mode != "static"
            or remasking != "low_confidence"
        ):
            raise ValueError(
                "Union commitment requires TSE selection, static weights and low-confidence remasking"
            )
        if capture_logits:
            raise ValueError(
                "Dense aligned-logit capture requires CTCA projection mode"
            )
        if not inputs or min(max_new_tokens, steps, block_size) < 1:
            raise ValueError(
                "Union commitment requires inputs and positive generation sizes"
            )
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        master = [torch.as_tensor(prompt).flatten().tolist() for prompt in inputs]
        if auxiliary_inputs is None:
            auxiliary_inputs = [
                self.auxiliary_tokenizer(
                    self.master_tokenizer.decode(
                        prompt, clean_up_tokenization_spaces=False
                    ),
                    add_special_tokens=False,
                )["input_ids"]
                for prompt in master
            ]
        if len(auxiliary_inputs) != len(inputs):
            raise ValueError("auxiliary_inputs must align with inputs")
        auxiliary = [
            torch.as_tensor(prompt).flatten().tolist() for prompt in auxiliary_inputs
        ]
        prompts = (
            list(zip(master, auxiliary))
            if self.master_index == 0
            else list(zip(auxiliary, master))
        )
        canvases = [[None] * max_new_tokens for _ in prompts]
        blocks = math.ceil(max_new_tokens / block_size)
        for start in range(0, max_new_tokens, block_size):
            stop = min(start + block_size, max_new_tokens)
            schedule = get_num_transfer_tokens(
                torch.tensor(
                    [[value is None for value in row[start:stop]] for row in canvases]
                ),
                math.ceil(steps / blocks),
                self.scheduler,
                stochastic=stochastic_transfer,
            )
            for counts in schedule.T.tolist():
                active = [index for index, count in enumerate(counts) if count]
                if not active:
                    continue
                views = [
                    self._native_views(prompts[index], canvases[index])
                    for index in active
                ]
                predictions = self._predict(views, (temperature_a, temperature_b))
                for batch_row, sample in enumerate(active):
                    canvas = canvases[sample]
                    rows, probabilities = zip(
                        *(prediction[batch_row] for prediction in predictions)
                    )
                    slots = [
                        slot for slot in range(start, stop) if canvas[slot] is None
                    ]
                    scores = _score_routes(self.vocabs, rows, probabilities, slots)
                    canvases[sample] = self._select(
                        canvas, prompts[sample], scores, counts[sample], alpha
                    )
                del predictions, probabilities
        answers = []
        for canvas in canvases:
            if None in canvas:
                raise ValueError("Union schedule ended with unresolved shared masks")
            stop = canvas.index(_Control.END) if _Control.END in canvas else len(canvas)
            answers.append("".join(canvas[:stop]))
        return answers
