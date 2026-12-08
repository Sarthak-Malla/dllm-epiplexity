"""Run relay checks with pytest scripts/tests/test_heterogeneous_relay.py."""

from itertools import groupby

from tokenizers.decoders import ByteLevel

from .canvas import Canvas


def _convert_region(ids, source, target):
    def token_kind(token):
        if token == source.mask_id:
            return "mask"
        if token == source.eos_id:
            return "eos"
        if token == source.eot_id:
            return "eot"
        return "visible"

    converted = []
    for kind, group in groupby(ids.tolist(), key=token_kind):
        span = list(group)
        if kind == "mask":
            converted.extend([target.mask_id] * len(span))
        elif kind == "eos":
            converted.extend([target.eos_id] * len(span))
        elif kind == "eot":
            terminal = target.eot_id if target.eot_id is not None else target.eos_id
            converted.extend([terminal] * len(span))
        else:
            visible = source.decode(span)
            reserved = set(target.commit_suppressed_ids) | target.terminal_ids
            if "\ufffd" in visible:
                # A masked run can split a UTF-8 character across byte-level tokens.
                # Transfer those original bytes instead of encoding a replacement glyph.
                partial = _transfer_bytes(span, source.tokenizer, target.tokenizer)
                if partial is not None and not reserved.intersection(partial):
                    converted.extend(partial)
                    continue
                raise ValueError(f"cannot faithfully convert visible span {visible!r}")
            native = target.encode(visible)
            if not native or reserved.intersection(native) or target.decode(native) != visible:
                raise ValueError(f"cannot faithfully convert visible span {visible!r}")
            converted.extend(native)
    return target.tensor(converted)


def _transfer_bytes(span, source, target):
    def uses_byte_alphabet(tokenizer):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        return hasattr(tokenizer, "byte_encoder") or (
            backend is not None and isinstance(backend.decoder, ByteLevel)
        )

    if not uses_byte_alphabet(source) or not uses_byte_alphabet(target):
        return None
    # Dream and Hugging Face's ByteLevel BPE use the same reversible byte alphabet.
    from dllm.pipelines.dream.models.tokenization_dream import bytes_to_unicode

    alphabet = bytes_to_unicode()
    symbols = set(alphabet.values())
    pieces = source.convert_ids_to_tokens(span)
    if any(piece is None or not set(piece) <= symbols for piece in pieces):
        return None
    vocab = target.get_vocab()
    try:
        return [vocab[symbol] for piece in pieces for symbol in piece]
    except KeyError:
        return None


def relay_canvas(winner, source, recipient, target):
    """Build a new target canvas while retaining its model-native frozen regions."""
    generations = []
    for name in ("reasoning", "answer"):
        tokens = winner.ids[getattr(winner, name)]
        try:
            converted = (
                tokens.to(target.device)
                if source.shares_token_ids_with(target)
                else _convert_region(tokens, source, target)
            )
        except ValueError as error:
            raise ValueError(f"{source.name} -> {target.name}, {name}: {error}") from error
        generations.append(converted)
    reasoning, answer = generations
    target.validate_length(
        recipient.prompt.numel()
        + recipient.delimiter.numel()
        + reasoning.numel()
        + answer.numel()
    )
    return Canvas.build(recipient.prompt, reasoning, recipient.delimiter, answer)
