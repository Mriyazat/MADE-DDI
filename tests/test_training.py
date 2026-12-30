"""CPU checks for the executable training objectives, with synthetic pairs."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from src.training import sft_train as sft, dpo_mirror as dpo


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] for m in messages)

    def encode(self, text, **kwargs):
        # Use distinct tokens for the first pieces of b_to_a and bidirectional.
        return [128 if text.startswith("bid", i) else ord(ch) for i, ch in enumerate(text)]

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i+1) for i in range(len(text))]}


def example(order):
    trace = dict(steps=[dict(direction_tag="n/a", claim="shared")],
                 final_answer=dict(family="Efficacy", subtype="therapeutic_efficacy",
                                   direction_tag="a_to_b" if order == "ab" else "b_to_a"))
    return dict(pair_id="x", input_order=order, tier="full_correct", family="Efficacy",
                sample_weight=.7, messages=[dict(role="user", content=order),
                                            dict(role="assistant", content=sft.render(trace))])


def prediction(x):
    return lambda **kw: SimpleNamespace(logits=x)


def test_pair_integrity(tmp_path):
    path = tmp_path / "pairs"
    a, b = example("ab"), example("ba")
    path.write_text(json.dumps(a))
    with pytest.raises(ValueError, match="missing mirror"):
        sft.paired_records(path)
    path.write_text("\n".join(json.dumps(dict(row, pair_id=k)) for k in "xy" for row in (b, a)))
    assert sft.paired_records(path)[0] == (a, b, .7, 2)
    with pytest.raises(ValueError, match="truncated"):
        sft.Collator(Tokenizer(), 5)(sft.paired_records(path))


def test_sft_forward_alignment_and_gradient_scope():
    batch = sft.Collator(Tokenizer())([(example("ab"), example("ba"), .7, 4)])
    ids, pos = batch["direction_ids"], batch["direction_pos"]
    for i, order in enumerate(("ab", "ba")):
        text = example(order)["messages"][-1]["content"]
        assert pos[i] == 2 + text.rindex(order[0]+"_to_") - 1
        assert batch["labels"][i, pos[i]+1] == ids[i]
    x = torch.zeros(2, batch["labels"].size(1), 129)
    x[0, pos[0], ids[0]] = 3
    x[1, pos[1], ids[1]] = 1
    x[0, batch["family_mask"][0].nonzero()[0], 72] = 4
    x.requires_grad_()
    plain = sft.loss(prediction(x), batch, "disabled")[0]
    loss = sft.loss(prediction(x), batch)[0]
    p = torch.tensor([3., 0., 0., 0.]).softmax(0)
    q = torch.tensor([1., 0., 0., 0.]).softmax(0)
    expected = .7 / 2 * .1 * (p * (p.log()-q.log())).sum()
    assert torch.allclose(loss-plain, expected, atol=1e-6)
    (loss-plain).backward()
    assert x.grad.nonzero().tolist() == sorted(
        [[i, int(pos[i]), int(k)] for i in range(2) for k in ids])
    for mode in ("direction_family", "whole_trace"):
        assert sft.loss(prediction(x), batch, mode)[0] > loss


def test_dpo_forward_and_frozen_reference():
    pair = dict(prompt=example("ab")["messages"][:1],
                chosen=example("ab")["messages"][1]["content"],
                rejected=example("ba")["messages"][1]["content"],
                chosen_steps=[.6, .9], rejected_steps=[.6, .7])
    collate = dpo.Collator(Tokenizer())
    with pytest.raises(ValueError, match="identical explanation"):
        collate([dict(pair, rejected=pair["rejected"].replace("shared", "changed"))])
    with pytest.raises(ValueError, match="probability"):
        collate([dict(pair, rejected_steps=[.5])])
    batch = collate([pair, dict(pair, chosen_steps=[1., 1.], rejected_steps=[0., 0.])])
    policy = torch.zeros(4, batch["labels"].size(1), 129, requires_grad=True)
    ref = torch.zeros_like(policy, requires_grad=True)
    value, _ = dpo.loss(prediction(policy), prediction(ref), batch)
    assert value.item() == pytest.approx(1.01*math.log(2))
    value.backward()
    assert ref.grad is None
    assert not policy.grad[:, 0].any()
    assert policy.grad[0].norm().item() == pytest.approx(.01*policy.grad[2].norm().item(), rel=1e-4)


def test_verifier_scores_both_final_answers():
    from src.teacher.score_preferences import score

    pair = dict(prompt=example("ab")["messages"][:1], pair_id="x",
                chosen=example("ab")["messages"][1]["content"],
                rejected=example("ba")["messages"][1]["content"])

    class Verifier:
        def score(self, question, solution):
            assert question == "ab" and "shared" in solution
            return [.5, .9 if "direction=a_to_b" in solution else .1]

    scored = score(pair, Verifier())
    assert scored["chosen_steps"] == [.5, .9]
    assert scored["rejected_steps"] == [.5, .1]
    with pytest.raises(ValueError, match="missing or invalid"):
        score(pair, SimpleNamespace(score=lambda q, s: [.5]))
