"""Differentiable reference for the objectives in Section 3 and Appendix A.

One row per unordered pair. Logits are ordered first-to-second,
second-to-first, bidirectional, unspecified. Sequence NLL includes the
explanation and the structured answer, excluding prompt and padding.
"""
import torch
from torch.nn import functional as F


def mirror_kl(ab, ba):
    """KL(rho_AB || T rho_BA), evaluated only at the direction field."""
    if ab.shape != ba.shape or ab.shape[-1] != 4:
        raise ValueError("Expected matching four-way direction logits")
    p = F.log_softmax(ab.float(), dim=-1)
    q = F.log_softmax(ba.float()[..., [1, 0, 2, 3]], dim=-1)
    return (p.exp() * (p - q)).sum(-1)


def supervised_loss(nll_ab, nll_ba, ab, ba, audit, family_size, strength=0.1, extra_kl=0.):
    """Apply the pair weight to the full loss, then average over pairs."""
    if (family_size <= 0).any():
        raise ValueError("Family counts must be positive")
    loss = nll_ab + nll_ba + strength * (mirror_kl(ab, ba) + extra_kl)
    return (audit * loss / family_size.sqrt()).mean()


def reward(steps):
    """One sequence (optional left padding with ones) of acceptance probabilities per row, final step last."""
    return steps.amin(-1) + 0.05 * steps[..., -1]


def preference_loss(policy, reference, chosen_steps, rejected_steps, beta=0.1):
    """Log probabilities have columns [chosen, rejected]. Keep both scorers fixed."""
    if policy.shape != reference.shape or policy.shape[-1] != 2:
        raise ValueError("Expected two sequence log probabilities per comparison")
    weight = (reward(chosen_steps) - reward(rejected_steps)).detach().clamp(0, 1)
    relative = policy - reference.detach()
    margin = relative[..., 0] - relative[..., 1]
    return -(weight * F.logsigmoid(beta * margin)).sum()
