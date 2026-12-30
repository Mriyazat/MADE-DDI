"""Reward-gap weighted DPO with a frozen SFT reference."""
import json
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from src.checks import SWAP
from src.objectives import preference_loss
from src.training.paired import arguments, encode, padded, records, response_nll, train


def validate_edit(row):
    chosen, rejected = (json.loads(row[k]) for k in ("chosen", "rejected"))
    a, b = chosen.pop("final_answer"), rejected.pop("final_answer")
    changed = {k for k in a if a[k] != b.get(k)}
    if (chosen != rejected or a.keys() != b.keys() or len(changed) != 1
            or not changed <= {"family", "subtype", "direction_tag"}):
        raise ValueError("Expected one edited answer field and an identical explanation")
    if "direction_tag" in changed and SWAP[a["direction_tag"]] != b["direction_tag"]:
        raise ValueError("Expected a one-way direction reversal")
    return len(chosen["steps"]) + 1


@dataclass
class Collator:
    tokenizer: object
    max_length: int = 4096

    def __call__(self, pairs):
        encoded, scores = [], []
        for row in pairs:
            expected = validate_edit(row)
            for side in ("chosen", "rejected"):
                values = torch.tensor(row[side + "_steps"], dtype=torch.float32)
                if values.shape != (expected,) or not ((values >= 0) & (values <= 1)).all():
                    raise ValueError("Supply one probability per step including the final answer")
                scores.append(values)
                encoded.append(encode(self.tokenizer, row["prompt"], row[side], self.max_length))
        # Left-pad with 1 so the minimum and the final score are unchanged.
        steps = pad_sequence([s.flip(0) for s in scores], batch_first=True, padding_value=1.).flip(1)
        return dict(**padded(encoded, self.tokenizer), steps=steps)


def loss(model, reference, batch, beta=0.1):
    inputs = {key: batch[key] for key in ("input_ids", "attention_mask")}

    def log_probs(outputs):
        nll = response_nll(outputs.logits, batch["labels"])
        return -nll.float().sum(dim=1).reshape(-1, 2)

    with torch.no_grad():
        ref = log_probs(reference(**inputs))
    outputs = model(**inputs)
    steps = batch["steps"]
    return preference_loss(log_probs(outputs), ref, steps[::2], steps[1::2], beta), outputs


if __name__ == "__main__":
    args = arguments(preference=True)
    train(args, list(records(args.pref_file)), Collator, loss)
