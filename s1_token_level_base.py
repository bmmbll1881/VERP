"""
S1 参考骨架：token 级概率与对齐（DPO / GRPO 共用地基）
=========================================================
独立运行（只需 torch）：`python s1_token_level_base.py`，用 DummyLM 演示四个机制：
0 占位 mask / 逐 token ratio / PPO clip / DPO pair loss。

约定：log_probs 返回长度 T；第 0 位固定 0，第 t 位（t>=1）是位置 t-1 对 token t 的 next-token logprob。

迁移到 E:/PycharmProjects/agentStudy/rl-agent-study 时：
  - DummyLM 换成 tiny_llm.TinyLM
  - 本文件的 log_probs 换成 tiny_llm.loss.token_logprobs（返回 T-1，mask 按 ids[:,1:] 对齐）
  - 完整实现见 small-ppo/dpo_from_scratch.py
"""

import torch
import torch.nn.functional as F
from torch import nn


class DummyLM(nn.Module):
    def __init__(self, vocab: int = 10, hidden: int = 16):
        super().__init__()
        self.vocab = vocab
        self.embed = nn.Linear(vocab, hidden)
        self.head = nn.Linear(hidden, vocab)

    def log_probs(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return T next-token logprobs, with position 0 fixed at 0.

        For t >= 1, position t is token t's logprob from position t - 1.
        """
        one_hot = F.one_hot(tokens, self.vocab).float()
        logits = self.head(self.embed(one_hot))
        next_logp = (
            F.log_softmax(logits[:-1], dim=-1)
            .gather(1, tokens[1:].unsqueeze(1))
            .squeeze(1)
        )
        return torch.cat((tokens.new_zeros(1, dtype=torch.float), next_logp))


def build_datum(prompt_len: int, response_tokens, response_logprobs, advantage: float):
    """Build equal-length prompt-zero and response-loss tensors."""
    response_tokens, response_logprobs = list(response_tokens), list(response_logprobs)
    assert len(response_tokens) == len(response_logprobs)
    n = len(response_tokens)
    return (
        torch.tensor([0] * prompt_len + response_tokens),
        torch.tensor([0.0] * prompt_len + response_logprobs, dtype=torch.float),
        torch.tensor([0.0] * prompt_len + [advantage] * n),
        torch.tensor([0.0] * prompt_len + [1.0] * n),
    )


def per_token_ratio(new_logp, old_logp, mask):
    return torch.exp(new_logp - old_logp) * mask + (1.0 - mask)


def clipped_surrogate(ratio, advantage, mask, clip_eps=0.2):
    unclipped, clipped = (
        ratio * advantage,
        torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage,
    )
    return (-torch.min(unclipped, clipped) * mask).sum() / mask.sum().clamp(min=1.0)


def dpo_pair_loss(
    chosen_pi,
    chosen_ref,
    rejected_pi,
    rejected_ref,
    chosen_mask,
    rejected_mask,
    beta=0.1,
):
    """DPO loss using separate means for chosen and rejected trajectories."""
    chosen_mean = (
        (chosen_pi - chosen_ref) * chosen_mask
    ).sum() / chosen_mask.sum().clamp(min=1.0)
    rejected_mean = (
        (rejected_pi - rejected_ref) * rejected_mask
    ).sum() / rejected_mask.sum().clamp(min=1.0)
    return -F.logsigmoid(beta * (chosen_mean - rejected_mean))


if __name__ == "__main__":
    torch.manual_seed(0)
    policy, reference = DummyLM(), DummyLM()
    reference.load_state_dict(policy.state_dict())
    reference.requires_grad_(False)
    ids, prompt_len = torch.tensor([3, 1, 4, 1, 5, 9, 2]), 3
    pi_logp = policy.log_probs(ids)
    with torch.no_grad():
        ref_logp = reference.log_probs(ids)
    tgt, lp, adv, mask = build_datum(
        prompt_len, ids[3:].tolist(), pi_logp[3:].detach().tolist(), 1.0
    )
    assert len(tgt) == len(lp) == len(mask) == len(ids) == 7
    assert mask[:prompt_len].eq(0).all() and mask[prompt_len:].eq(1).all()
    print("token table:")
    for i, (token, value) in enumerate(zip(tgt.tolist(), mask.tolist())):
        print(
            f"  {i}: token={token} {'prompt:zero' if value == 0 else 'response:loss'}"
        )
    ratio = per_token_ratio(pi_logp, pi_logp.detach(), mask)
    assert torch.allclose(ratio, torch.ones_like(ratio))
    loss = clipped_surrogate(ratio, adv, mask)
    assert torch.isclose(loss, torch.tensor(-1.0), atol=1e-6)
    print("clip loss:", round(loss.detach().item(), 6), "(ratio=1, advantage=1 -> -1)")
    balanced_adv = adv.clone()
    balanced_adv[prompt_len:] = torch.tensor([1.0, -1.0, 1.0, -1.0])
    balanced_loss = clipped_surrogate(ratio, balanced_adv, mask)
    assert torch.isclose(balanced_loss, torch.tensor(0.0), atol=1e-6)
    print("balanced clip loss:", round(balanced_loss.detach().item(), 6))
    rejected_ids = torch.tensor([3, 1, 4, 1, 5, 9])
    rejected_mask = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    rejected_pi = policy.log_probs(rejected_ids) - 0.5
    with torch.no_grad():
        rejected_ref = reference.log_probs(rejected_ids)
    dloss = dpo_pair_loss(
        pi_logp, ref_logp, rejected_pi, rejected_ref, mask, rejected_mask
    )
    assert dloss.detach().item() < 0.69
    dloss.backward()
    assert all(parameter.grad is None for parameter in reference.parameters())
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in policy.parameters()
    )
    print("dpo loss:", round(dloss.detach().item(), 4), "(unequal-length pair)")
    print("S1 自测通过")
