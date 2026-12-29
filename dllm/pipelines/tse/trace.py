"""Summarize TSE denoising steps when a GSM8K study trace is enabled."""

import torch


def jensen_shannon_divergence(a, b):
    midpoint = (a + b) / 2
    # Entropy form handles exact zero probabilities, including suppressed tokens.
    return (torch.special.entr(midpoint) - (
        torch.special.entr(a) + torch.special.entr(b)
    ) / 2).sum(dim=-1).clamp_min(0)


def _top_support(a, b):
    k = min(32, a.size(-1))
    ids = torch.cat((a.topk(k).indices, b.topk(k).indices), dim=-1).sort().values
    unique = torch.ones_like(ids, dtype=torch.bool)
    unique[:, 1:] = ids[:, 1:] != ids[:, :-1]
    a_kept = a.gather(-1, ids).masked_fill(~unique, 0)
    b_kept = b.gather(-1, ids).masked_fill(~unique, 0)
    return ids, a_kept, b_kept


def summarize_step(distributions, masked, count, step, details):
    """Summarize one example before writing to its shared continuation."""
    offsets = masked.nonzero().flatten()
    # Use the same full-canvas selection as the decoder, including ties.
    proposals = {}
    selections = {}
    for name, dist in distributions.items():
        confidence, tokens = dist[0].max(dim=-1)
        chosen = confidence.masked_fill(~masked, -torch.inf).topk(count).indices
        selected = torch.zeros_like(masked)
        selected[chosen] = True
        proposals[name] = tokens[masked]
        selections[name] = selected[masked]

    fusion_selected = selections["fused"]
    fusion_tokens = proposals["fused"]
    # Bound scratch memory when computing full-vocabulary JSD on a large canvas.
    metrics = torch.cat([
        distribution_metrics(
            distributions["a"][0, positions], distributions["b"][0, positions],
            fused_tokens,
        )
        for positions, fused_tokens in zip(offsets.split(16), fusion_tokens.split(16))
    ])
    full_jsd, top32_jsd, a_mass, b_mass, outside = metrics.unbind(dim=-1)
    changes = {}
    changed_positions = torch.zeros_like(fusion_selected)
    for name in ("a", "b"):
        selected = selections[name]
        added = fusion_selected & ~selected
        removed = selected & ~fusion_selected
        token_changed = fusion_selected & selected & (fusion_tokens != proposals[name])
        changed_positions |= added | removed | token_changed
        changes[name] = torch.stack((added.sum(), removed.sum(), token_changed.sum()))

    summary = torch.stack((
        full_jsd.mean(),
        top32_jsd.mean(),
        (proposals["a"] != proposals["b"]).float().mean(),
        a_mass.mean().clamp_max(1),
        b_mass.mean().clamp_max(1),
        (outside.bool() & fusion_selected).sum(),
        *changes["a"],
        *changes["b"],
    )).tolist()
    filled = masked.numel() - offsets.numel()
    row = {
        "step": step,
        "masks_remaining": offsets.numel(),
        "fraction_filled": filled / masked.numel(),
        "progress_bin": 10 * filled // masked.numel(),
        "jsd": summary[0],
        "top32_jsd": summary[1],
        "top_token_disagreement": summary[2],
        "top32_union_mass_a": summary[3],
        "top32_union_mass_b": summary[4],
        "fusion_commits": count,
        "fusion_commits_outside_top32_union": int(summary[5]),
        "changes": {
            name: dict(zip(("positions_added", "positions_removed", "tokens_changed"),
                           map(int, summary[index:index + 3])))
            for name, index in (("a", 6), ("b", 9))
        },
    }
    if details:
        selected_offsets = changed_positions.nonzero().flatten()[:4]
        row["distributions"] = diagnostic_distributions(offsets[selected_offsets], distributions)
        for name in proposals:
            selected = selections[name][selected_offsets].tolist()
            tokens = proposals[name][selected_offsets].tolist()
            for diagnostic, commit, token in zip(row["distributions"], selected, tokens):
                diagnostic[name]["selected"] = commit
                diagnostic[name]["proposed_token_id"] = token
    return row


def distribution_metrics(a, b, fused_tokens):
    ids, a_kept, b_kept = _top_support(a, b)
    a_mass, b_mass = a_kept.sum(-1), b_kept.sum(-1)
    a_tail = (1 - a_mass).clamp_min(0).unsqueeze(-1)
    b_tail = (1 - b_mass).clamp_min(0).unsqueeze(-1)
    top32_jsd = jensen_shannon_divergence(
        torch.cat((a_kept, a_tail), dim=-1),
        torch.cat((b_kept, b_tail), dim=-1),
    )
    outside = ~(ids == fused_tokens[:, None]).any(-1)
    return torch.stack((jensen_shannon_divergence(a, b), top32_jsd, a_mass, b_mass, outside), dim=-1)


def diagnostic_distributions(offsets, distributions):
    records = [{"offset": offset} for offset in offsets.tolist()]
    for name, distribution in distributions.items():
        values, ids = distribution[0, offsets].topk(min(32, distribution.size(-1)))
        tails = (1 - values.sum(-1)).clamp_min(0)
        for record, token_ids, probabilities, tail in zip(
            records, ids.tolist(), values.tolist(), tails.tolist()
        ):
            record[name] = {
                "token_ids": token_ids,
                "probabilities": probabilities,
                "tail_mass": tail,
            }
    return records
