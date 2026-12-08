"""Exercise the LLaDA and Dream adapters with python -m dllm.pipelines.tie.eval."""

from functools import cached_property

import torch

from .canvas import Canvas

DELIMITER = "\nAnswer:"
CHECKPOINTS = {
    "llada": "GSAI-ML/LLaDA-8B-Instruct",
    "dream": "Dream-org/Dream-v0-Instruct-7B",
}


class DiffusionModelAdapter:
    def __init__(
        self, name, model, tokenizer, device, *, right_shift_logits, context_limit
    ):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.right_shift_logits = right_shift_logits
        self.context_limit = context_limit
        self.mask_id = tokenizer.mask_token_id
        self.eos_id = tokenizer.eos_token_id
        self.eot_id = getattr(tokenizer, "eot_token_id", None)
        if self.eot_id is None and getattr(tokenizer, "eot_token", None):
            self.eot_id = tokenizer.get_vocab().get(tokenizer.eot_token)
        if self.mask_id is None or self.eos_id is None or self.mask_id == self.eos_id:
            raise ValueError(f"{name} needs distinct native MASK and EOS token IDs")
        self.terminal_ids = {self.eos_id, self.eot_id} - {None}
        self.commit_suppressed_ids = sorted(
            (set(tokenizer.all_special_ids) | {self.mask_id}) - self.terminal_ids
        )
        token_ids = set(tokenizer.get_vocab().values())
        self.vocab_size = max(token_ids) + 1
        self.unused_ids = sorted(set(range(self.vocab_size)) - token_ids)

    @cached_property
    def tokenizer_layout(self):
        return (
            type(self.tokenizer),
            self.tokenizer.get_vocab(),
            self.mask_id,
            self.eos_id,
            self.eot_id,
        )

    def shares_token_ids_with(self, other):
        return self.tokenizer is other.tokenizer or (
            self.tokenizer_layout == other.tokenizer_layout
        )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def initialize_canvas(
        self, prompt, generation_length, answer_slots, delimiter=DELIMITER
    ):
        prompt_ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        delimiter_ids = self.encode(delimiter)
        reasoning_slots = generation_length - answer_slots - len(delimiter_ids)
        if not prompt_ids or not delimiter_ids or reasoning_slots < 1:
            raise ValueError(f"{self.name} cannot construct a reasoning/answer canvas")
        self.validate_length(len(prompt_ids) + generation_length)
        return Canvas.build(
            self.tensor(prompt_ids),
            self.tensor([self.mask_id] * reasoning_slots),
            self.tensor(delimiter_ids),
            self.tensor([self.mask_id] * answer_slots),
        )

    def tensor(self, ids):
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def validate_length(self, length):
        if length > self.context_limit:
            raise ValueError(
                f"{self.name} canvas length {length} exceeds context {self.context_limit}"
            )

    def forward(self, canvas):
        # One unpadded canvas with full attention. Dream predicts the next slot.
        logits = self.model(canvas.ids[None, :], use_cache=False).logits[0]
        if self.unused_ids:
            logits[:, self.unused_ids] = -torch.inf
        if self.right_shift_logits:
            logits = torch.cat((logits[:1], logits[:-1]), dim=0)
        return logits[:, : self.vocab_size]

    def decode_region(self, ids):
        visible = []
        for token in ids.tolist():
            if token in self.terminal_ids:
                break
            visible.append(token)
        return self.decode(visible)


def load_adapter(name, device, revision=None):
    from dllm.utils import ModelArguments, get_model, get_tokenizer

    device = torch.device(device)
    arguments = ModelArguments(model_name_or_path=CHECKPOINTS[name])
    model = get_model(arguments, device_map={"": str(device)}, revision=revision)
    config = model.config
    resolved_revision = getattr(config, "_commit_hash", None) or revision
    tokenizer = get_tokenizer(arguments, revision=resolved_revision)
    mask_id = getattr(config, "mask_token_id", None)
    if tokenizer.mask_token_id is None and isinstance(mask_id, int):
        tokenizer.mask_token = tokenizer.convert_ids_to_tokens(mask_id)
    limits = [
        limit
        for limit in (
            getattr(config, "max_position_embeddings", None),
            getattr(config, "max_sequence_length", None),
            getattr(tokenizer, "model_max_length", None),
        )
        if isinstance(limit, int) and 0 < limit < 10**12
    ]
    if not limits:
        raise ValueError(f"No context limit declared for {name}")
    return DiffusionModelAdapter(
        name,
        model.eval(),
        tokenizer,
        device,
        right_shift_logits=name == "dream",
        context_limit=min(limits),
    )
