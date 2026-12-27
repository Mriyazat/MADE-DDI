import math
import pytest
from src.checks import SWAP, Answer, order_checks, complete_coverage


def test_wrong_twice():
    gold = Answer("family", "subtype", "a_to_b")
    assert gold.swapped().swapped() == gold
    assert all(SWAP[SWAP[x]] == x for x in SWAP)
    r = order_checks(gold.swapped(), gold, gold)
    assert r["agreement"] and not r["direction_correct_twice"]
    assert order_checks(gold, None, gold)["agreement"] is None
    assert complete_coverage([["x"], ["y"]], {"x","y"})
    assert not complete_coverage([], {"x"})
    assert not complete_coverage([["x"], ["z"]], {"x","y"})


def test_direction_only():
    import torch
    from src.objectives import mirror_kl, supervised_loss
    ab = torch.tensor([[3., 1., 0., 0.]], requires_grad=True)
    ba = torch.tensor([[1., 3., 0., 0.]])
    assert mirror_kl(ab, ba).abs().item() < 1e-6
    assert mirror_kl(ab, ab).item() > 0
    loss = supervised_loss(2., 4., ab, ba, torch.tensor([0.5]), torch.tensor([4]))
    assert loss.item() == pytest.approx(1.5)
    loss.backward()
    assert torch.isfinite(ab.grad).all()


def test_controlled_preference():
    import torch
    from src.objectives import reward, preference_loss
    chosen = torch.tensor([[0.6, 0.9]])
    rejected = torch.tensor([[0.6, 0.7]])
    assert reward(chosen).item() == pytest.approx(0.645)
    logp = torch.zeros(1, 2, requires_grad=True)
    loss = preference_loss(logp, logp, chosen, rejected)
    assert loss.item() == pytest.approx(0.01 * math.log(2), abs=1e-7)
    loss.backward()
    assert logp.grad[0,0] < 0 < logp.grad[0,1]
    assert preference_loss(logp, logp, rejected, chosen).item() == 0
