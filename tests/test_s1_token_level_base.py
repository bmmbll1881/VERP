"""Unit tests for s1_token_level_base.py token-level masks, PPO clip, and DPO loss."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import s1_token_level_base as s1  # noqa: E402


def test_dummy_lm_log_probs_matches_manual_log_softmax() -> None:
    torch.manual_seed(7)
    lm = s1.DummyLM(vocab=8, hidden=12)
    tokens = torch.tensor([2, 5, 1, 7, 3])
    out = lm.log_probs(tokens)

    assert out.shape == (len(tokens),)
    assert out[0].item() == 0.0

    with torch.no_grad():
        one_hot = F.one_hot(tokens, 8).float()
        logits = lm.head(lm.embed(one_hot))
        expected = F.log_softmax(logits[:-1], dim=-1).gather(1, tokens[1:].unsqueeze(1)).squeeze(1)
    assert torch.allclose(out[1:], expected, atol=1e-6)


def test_build_datum_zeros_prompt_and_validates_lengths() -> None:
    tgt, lp, adv, mask = s1.build_datum(3, [4, 5, 6], [-0.1, -0.2, -0.3], 1.5)
    assert tgt.tolist() == [0, 0, 0, 4, 5, 6]
    assert torch.allclose(lp[:3], torch.zeros(3))
    assert torch.allclose(lp[3:], torch.tensor([-0.1, -0.2, -0.3]))
    assert torch.allclose(adv[:3], torch.zeros(3))
    assert torch.allclose(adv[3:], torch.full((3,), 1.5))
    assert torch.equal(mask, torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))

    with pytest.raises(AssertionError):
        s1.build_datum(2, [1, 2], [-0.5], 1.0)


def test_per_token_ratio_respects_mask() -> None:
    new_logp = torch.tensor([-5.0, -2.0, -1.0, -0.5])
    old_logp = torch.tensor([-1.0, -1.0, -1.5, -0.5])
    mask = torch.tensor([0.0, 0.0, 1.0, 1.0])

    ratio = s1.per_token_ratio(new_logp, old_logp, mask)
    expected = torch.tensor([1.0, 1.0, math.exp(0.5), 1.0])
    assert torch.allclose(ratio, expected, atol=1e-6)


def test_clipped_surrogate_pessimistic_clipping_and_zero_mask() -> None:
    mask = torch.tensor([0.0, 1.0, 1.0])

    # ratio == 1 everywhere, positive advantage => -1.0
    ones = torch.ones(3)
    loss_unit = s1.clipped_surrogate(ones, torch.tensor([0.0, 1.0, 1.0]), mask)
    assert torch.isclose(loss_unit, torch.tensor(-1.0), atol=1e-6)

    # Balanced advantages => 0.0
    loss_bal = s1.clipped_surrogate(ones, torch.tensor([0.0, 1.0, -1.0]), mask)
    assert torch.isclose(loss_bal, torch.tensor(0.0), atol=1e-6)

    # Positive advantage with ratio > 1 + eps is clipped to (1 + eps) * adv
    high_ratio = torch.tensor([1.0, 2.0, 2.0])
    loss_pos = s1.clipped_surrogate(high_ratio, torch.tensor([0.0, 1.0, 1.0]), mask, clip_eps=0.2)
    assert torch.isclose(loss_pos, torch.tensor(-1.2), atol=1e-6)

    # Negative advantage with ratio > 1 + eps is NOT capped downward (pessimistic min picks unclipped ratio*adv)
    loss_neg_high = s1.clipped_surrogate(high_ratio, torch.tensor([0.0, -1.0, -1.0]), mask, clip_eps=0.2)
    assert torch.isclose(loss_neg_high, torch.tensor(2.0), atol=1e-6)

    # Negative advantage with ratio < 1 - eps is clipped at (1 - eps) * adv
    low_ratio = torch.tensor([1.0, 0.3, 0.3])
    loss_neg_low = s1.clipped_surrogate(low_ratio, torch.tensor([0.0, -1.0, -1.0]), mask, clip_eps=0.2)
    assert torch.isclose(loss_neg_low, torch.tensor(0.8), atol=1e-6)

    # All-zero mask returns finite 0.0
    zero_mask_loss = s1.clipped_surrogate(high_ratio, torch.tensor([1.0, 1.0, 1.0]), torch.zeros(3))
    assert torch.isfinite(zero_mask_loss)
    assert zero_mask_loss.item() == 0.0


def test_dpo_pair_loss_values_and_frozen_reference_gradients() -> None:
    torch.manual_seed(3)
    policy = s1.DummyLM(vocab=6, hidden=8)
    reference = s1.DummyLM(vocab=6, hidden=8)
    reference.load_state_dict(policy.state_dict())
    reference.requires_grad_(False)

    chosen_ids = torch.tensor([1, 2, 3, 4, 5])
    rejected_ids = torch.tensor([1, 2, 0, 1])
    chosen_mask = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0])
    rejected_mask = torch.tensor([0.0, 0.0, 1.0, 1.0])

    c_pi = policy.log_probs(chosen_ids)
    r_pi = policy.log_probs(rejected_ids)
    with torch.no_grad():
        c_ref = reference.log_probs(chosen_ids)
        r_ref = reference.log_probs(rejected_ids)

    # Identical policy & reference => loss == log(2)
    loss_tie = s1.dpo_pair_loss(c_pi, c_ref, r_pi, r_ref, chosen_mask, rejected_mask, beta=0.1)
    assert torch.isclose(loss_tie, torch.tensor(math.log(2.0)), atol=1e-6)

    # Better chosen relative to ref decreases loss
    loss_better = s1.dpo_pair_loss(c_pi + 0.5, c_ref, r_pi - 0.5, r_ref, chosen_mask, rejected_mask, beta=0.1)
    assert loss_better.item() < math.log(2.0)

    loss_better.backward()
    assert all(p.grad is None for p in reference.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.parameters())
