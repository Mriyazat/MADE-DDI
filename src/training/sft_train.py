"""Supervise both complete answers and align their direction distributions."""
import json
import math
from collections import Counter
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from src.checks import SWAP
from src.objectives import supervised_loss
from src.training.paired import arguments, encode, padded, records, response_nll, train

DIRECTIONS = ("a_to_b", "b_to_a", "bidirectional", "n/a")


def paired_records(path):
    groups = {}
    for row in records(path):
        if row["tier"] not in ("full_correct", "family_correct"):
            continue
        key, order = row["pair_id"], row["input_order"]
        group = groups.setdefault(key, {})
        if order not in ("ab", "ba") or order in group:
            raise ValueError(f"{key}: invalid or duplicate order {order}")
        group[order] = row
    counts = Counter()
    pairs = []
    for key, group in groups.items():
        if set(group) != {"ab", "ba"}:
            raise ValueError(f"{key}: missing mirror")
        ab, ba = group["ab"], group["ba"]
        if any(ab[k] != ba[k] for k in ("family", "sample_weight", "tier")):
            raise ValueError(f"{key}: inconsistent pair metadata")
        weight = float(ab["sample_weight"])  # prepared c_i * w_i, applied once
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{key}: invalid weight")
        counts[ab["family"]] += 1
        pairs.append((ab, ba, weight))
    return [(ab, ba, w, counts[ab["family"]]) for ab, ba, w in pairs]


def render(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


@dataclass
class Collator:
    tokenizer: object
    max_length: int = 4096

    def __post_init__(self):
        # Use the first distinguishing token, never a vocabulary-wide softmax.
        self.direction_ids = [
            self.tokenizer.encode(d, add_special_tokens=False)[0] for d in DIRECTIONS
        ]
        if len(set(self.direction_ids)) != 4:
            raise ValueError("Direction labels must start with four distinct tokens")

    def __call__(self, pairs):
        encoded, positions, families, weights, counts = [], [], [], [], []
        for ab, ba, weight, count in pairs:
            answers = []
            for row in (ab, ba):
                *prompt, reply = row["messages"]
                if reply["role"] != "assistant":
                    raise ValueError("Missing assistant response")
                obj = json.loads(reply["content"])
                answer = obj["final_answer"]
                answers.append(answer)
                response = render(obj)
                item = encode(self.tokenizer, prompt, response, self.max_length)
                ids, _, starts = item
                start = response.index('"final_answer":{')
                def field(name):
                    marker = render(name) + ':"'
                    return response.index(marker, start) + len(marker)
                pos = starts[field("direction_tag")]
                if ids[pos].item() != self.direction_ids[DIRECTIONS.index(answer["direction_tag"])]:
                    raise ValueError("Direction token does not match its in-context encoding")
                positions.append(pos - 1)
                f = field("family")
                families.append([i-1 for s, i in starts.items() if f <= s < f+len(answer["family"])])
                encoded.append(item)
            left, right = answers
            if (SWAP[left["direction_tag"]] != right["direction_tag"] or
                    any(left[k] != right[k] for k in ("family", "subtype"))):
                raise ValueError(f"{ab['pair_id']}: invalid mirrored labels")
            weights.append(weight)
            counts.append(count)
        batch = padded(encoded, self.tokenizer)
        mask = torch.zeros_like(batch["labels"][:, 1:], dtype=torch.bool)
        for i, indices in enumerate(families):
            mask[i, indices] = True
        return dict(**batch, direction_pos=torch.tensor(positions),
                    direction_ids=torch.tensor(self.direction_ids), family_mask=mask,
                    weights=torch.tensor(weights), counts=torch.tensor(counts))


def aligned_extra(logits, mask):
    """Mean forward KL over corresponding token positions in an ablation."""
    terms = []
    for i in range(0, len(logits), 2):
        a, b = (logits[j, :-1][mask[j]] for j in (i, i+1))
        if not len(a) or len(a) != len(b):
            raise ValueError("Ablation requires aligned, nonempty token spans")
        p, q = (F.log_softmax(x.float(), -1) for x in (a, b))
        terms.append((p.exp() * (p-q)).sum(-1).mean())
    return torch.stack(terms)


def loss(model, batch, mode="direction", strength=0.1):
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = outputs.logits
    labels = batch["labels"]
    active = labels[:, 1:] != -100
    nll = response_nll(logits, labels).float().sum(1) / active.sum(1)
    rows = torch.arange(len(logits), device=logits.device)
    scores = logits[rows, batch["direction_pos"]].index_select(1, batch["direction_ids"])
    extra = 0.
    if mode == "disabled":
        strength = 0.
    elif mode == "direction_family":
        extra = aligned_extra(logits, batch["family_mask"])
    elif mode == "whole_trace":
        # Compare corresponding response positions except the aligned direction token.
        mask = active.clone()
        mask[rows, batch["direction_pos"]] = False
        extra = aligned_extra(logits, mask)
    elif mode != "direction":
        raise ValueError(mode)
    value = supervised_loss(nll[::2], nll[1::2], scores[::2], scores[1::2],
                            batch["weights"], batch["counts"], strength, extra)
    return value, outputs


if __name__ == "__main__":
    args = arguments()
    train(args, paired_records(args.train_file), Collator, loss)
