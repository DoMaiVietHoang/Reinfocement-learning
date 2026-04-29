"""
PPO vs GRPO — Side-by-side comparison.

Cùng model, cùng prompt, cùng reward function. Chỉ khác thuật toán.
Chạy cả hai và so sánh đường cong reward.

Cài đặt:
    pip install torch transformers matplotlib

Chạy:
    python ppo_vs_grpo.py
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================================================================== #
# CONFIG — chung cho cả PPO và GRPO để so sánh công bằng
# =========================================================================== #
@dataclass
class Config:
    model_name: str = "sshleifer/tiny-gpt2"
    max_new_tokens: int = 16
    inner_epochs: int = 2
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    lr: float = 1e-5
    temperature: float = 1.0
    train_steps: int = 30
    seed: int = 0
    # GRPO-specific
    group_size: int = 8                # G completions / prompt
    # PPO-specific
    ppo_rollouts_per_step: int = 8     # để tổng số completion = group_size cho công bằng
    gae_lambda: float = 0.95
    gamma: float = 1.0                 # bandit-style: chỉ có reward cuối episode


# =========================================================================== #
# Reward function — đếm số chữ số trong completion
# =========================================================================== #
def reward_fn(text: str) -> float:
    if not text:
        return 0.0
    return sum(c.isdigit() for c in text) / len(text)


# =========================================================================== #
# Helpers chung
# =========================================================================== #
def selective_log_softmax(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)


def compute_logprobs(model, sequences, attention_mask, completion_start):
    out = model(input_ids=sequences, attention_mask=attention_mask)
    logits = out.logits[:, completion_start - 1 : -1, :]
    target_ids = sequences[:, completion_start:]
    return selective_log_softmax(logits, target_ids)


def build_completion_mask(completion_ids, eos_id):
    is_eos = completion_ids == eos_id
    L = completion_ids.shape[1]
    seq_len = torch.full(
        (completion_ids.size(0),), L, device=completion_ids.device, dtype=torch.long
    )
    has_eos = is_eos.any(dim=1)
    seq_len[has_eos] = is_eos.int().argmax(dim=1)[has_eos] + 1
    pos = torch.arange(L, device=completion_ids.device).unsqueeze(0)
    return (pos < seq_len.unsqueeze(1)).long(), seq_len


# =========================================================================== #
# ============================ GRPO IMPLEMENTATION ========================== #
# =========================================================================== #
class GRPOTrainer:
    """GRPO: KHÔNG có critic. Baseline = mean reward trong nhóm G completions."""

    def __init__(self, cfg: Config, device):
        self.cfg = cfg
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.policy = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device)
        self.ref_model = copy.deepcopy(self.policy).eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        # CHỈ optimize policy — không có critic!
        self.optim = AdamW(self.policy.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def rollout(self, prompts: List[str]):
        cfg = self.cfg
        # Lặp mỗi prompt G lần
        repeated = [p for p in prompts for _ in range(cfg.group_size)]
        enc = self.tokenizer(
            repeated, return_tensors="pt", padding=True, padding_side="left"
        ).to(self.device)
        prompt_len = enc["input_ids"].shape[1]

        sequences = self.policy.generate(
            **enc,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        attn = (sequences != self.tokenizer.pad_token_id).long()
        completion_ids = sequences[:, prompt_len:]
        completion_mask, seq_len = build_completion_mask(
            completion_ids, self.tokenizer.eos_token_id
        )

        old_logp = compute_logprobs(self.policy, sequences, attn, prompt_len)
        ref_logp = compute_logprobs(self.ref_model, sequences, attn, prompt_len)

        # Score
        rewards = []
        for i in range(completion_ids.size(0)):
            n = int(seq_len[i].item())
            text = self.tokenizer.decode(completion_ids[i, :n], skip_special_tokens=True)
            rewards.append(reward_fn(text))
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)

        # ===== ĐIỂM KHÁC BIỆT CỐT LÕI: GROUP-RELATIVE ADVANTAGE ===== #
        B, G = len(prompts), cfg.group_size
        grouped = rewards.view(B, G)
        mean = grouped.mean(dim=1, keepdim=True)
        std = grouped.std(dim=1, keepdim=True) + 1e-8
        advantages = ((grouped - mean) / std).view(B * G)
        # Mọi token trong cùng một completion chia sẻ cùng 1 advantage scalar.

        return {
            "sequences": sequences, "attn": attn, "mask": completion_mask,
            "old_logp": old_logp, "ref_logp": ref_logp,
            "advantages": advantages, "completion_start": prompt_len,
            "rewards": rewards,
        }

    def compute_loss(self, batch):
        cfg = self.cfg
        new_logp = compute_logprobs(
            self.policy, batch["sequences"], batch["attn"], batch["completion_start"]
        )
        ratio = torch.exp(new_logp - batch["old_logp"])

        adv = batch["advantages"].unsqueeze(1)             # (B*G, 1) — broadcast
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
        policy_term = torch.min(unclipped, clipped)

        # KL k3 estimator
        log_diff = batch["ref_logp"] - new_logp
        kl = torch.exp(log_diff) - log_diff - 1.0

        per_token_obj = policy_term - cfg.kl_coef * kl
        mask = batch["mask"].float()
        seq_obj = (per_token_obj * mask).sum(1) / mask.sum(1).clamp(min=1)
        return -seq_obj.mean()

    def step(self, prompts):
        self.policy.eval()
        batch = self.rollout(prompts)
        self.policy.train()
        for _ in range(self.cfg.inner_epochs):
            loss = self.compute_loss(batch)
            self.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optim.step()
        return loss.item(), batch["rewards"].mean().item()


# =========================================================================== #
# ============================ PPO IMPLEMENTATION =========================== #
# =========================================================================== #
class ValueHead(nn.Module):
    """Critic: dự đoán V(s) cho mỗi token. Là một linear head trên hidden states."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        return self.head(hidden_states).squeeze(-1)        # (B, T)


class PPOTrainer:
    """PPO: CÓ critic. Baseline = V(s) học bằng MSE."""

    def __init__(self, cfg: Config, device):
        self.cfg = cfg
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.policy = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device)
        self.ref_model = copy.deepcopy(self.policy).eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        # ===== ĐIỂM KHÁC BIỆT CỐT LÕI: CRITIC NETWORK ===== #
        hidden = self.policy.config.hidden_size if hasattr(self.policy.config, "hidden_size") \
                 else self.policy.config.n_embd
        self.value_head = ValueHead(hidden).to(device)

        # Optimize CẢ policy LẪN value head
        self.optim = AdamW(
            list(self.policy.parameters()) + list(self.value_head.parameters()),
            lr=cfg.lr,
        )

    def _values(self, sequences, attn, completion_start):
        """Tính V(s_t) cho mỗi token trong completion."""
        out = self.policy(
            input_ids=sequences, attention_mask=attn, output_hidden_states=True
        )
        hidden = out.hidden_states[-1]                     # (B, L, H)
        # V tại vị trí dự đoán token completion (giống như log-probs)
        return self.value_head(hidden[:, completion_start - 1 : -1, :])  # (B, L_comp)

    @torch.no_grad()
    def rollout(self, prompts: List[str]):
        cfg = self.cfg
        # PPO: chỉ 1 completion / prompt, nhưng ta làm nhiều prompt để batch tương đương
        repeated = [p for p in prompts for _ in range(cfg.ppo_rollouts_per_step)]
        enc = self.tokenizer(
            repeated, return_tensors="pt", padding=True, padding_side="left"
        ).to(self.device)
        prompt_len = enc["input_ids"].shape[1]

        sequences = self.policy.generate(
            **enc, max_new_tokens=cfg.max_new_tokens, do_sample=True,
            temperature=cfg.temperature, pad_token_id=self.tokenizer.pad_token_id,
        )
        attn = (sequences != self.tokenizer.pad_token_id).long()
        completion_ids = sequences[:, prompt_len:]
        completion_mask, seq_len = build_completion_mask(
            completion_ids, self.tokenizer.eos_token_id
        )

        old_logp = compute_logprobs(self.policy, sequences, attn, prompt_len)
        ref_logp = compute_logprobs(self.ref_model, sequences, attn, prompt_len)

        # ===== TÍNH VALUES TỪ CRITIC ===== #
        old_values = self._values(sequences, attn, prompt_len)  # (B, L_comp)

        # Score: reward chỉ ở token cuối cùng (sparse, sequence-level)
        rewards_seq = []
        for i in range(completion_ids.size(0)):
            n = int(seq_len[i].item())
            text = self.tokenizer.decode(completion_ids[i, :n], skip_special_tokens=True)
            rewards_seq.append(reward_fn(text))
        rewards_seq = torch.tensor(rewards_seq, dtype=torch.float32, device=self.device)

        # Reward dense: KL penalty per-token + final reward ở token cuối
        L_comp = completion_ids.shape[1]
        rewards = torch.zeros_like(old_logp)               # (B, L_comp)
        kl_per_tok = old_logp - ref_logp                   # forward KL approx
        rewards = rewards - cfg.kl_coef * kl_per_tok
        # Cộng final reward vào token cuối cùng của mỗi sequence
        for i in range(rewards.size(0)):
            last = int(seq_len[i].item()) - 1
            if last >= 0:
                rewards[i, last] = rewards[i, last] + rewards_seq[i]

        # ===== GAE: GENERALIZED ADVANTAGE ESTIMATION ===== #
        # advantage_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + ...
        # δ_t = r_t + γ V(s_{t+1}) - V(s_t)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros(rewards.size(0), device=self.device)
        # giả định V sau token cuối = 0
        next_value = torch.zeros(rewards.size(0), device=self.device)
        for t in reversed(range(L_comp)):
            mask_t = completion_mask[:, t].float()
            delta = rewards[:, t] + cfg.gamma * next_value - old_values[:, t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * last_gae
            advantages[:, t] = last_gae * mask_t
            next_value = old_values[:, t]

        returns = advantages + old_values                  # target cho value loss

        # Normalize advantages (chuẩn PPO, nhưng KHÔNG theo nhóm — global)
        flat_mask = completion_mask.bool()
        adv_flat = advantages[flat_mask]
        advantages = (advantages - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        return {
            "sequences": sequences, "attn": attn, "mask": completion_mask,
            "old_logp": old_logp, "old_values": old_values,
            "advantages": advantages, "returns": returns,
            "completion_start": prompt_len, "rewards": rewards_seq,
        }

    def compute_loss(self, batch):
        cfg = self.cfg
        new_logp = compute_logprobs(
            self.policy, batch["sequences"], batch["attn"], batch["completion_start"]
        )
        new_values = self._values(
            batch["sequences"], batch["attn"], batch["completion_start"]
        )

        ratio = torch.exp(new_logp - batch["old_logp"])
        adv = batch["advantages"]                          # PER-TOKEN advantage!
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
        policy_loss = -torch.min(unclipped, clipped)

        # ===== VALUE LOSS — không có ở GRPO ===== #
        v_clipped = batch["old_values"] + torch.clamp(
            new_values - batch["old_values"], -cfg.clip_eps, cfg.clip_eps
        )
        vl1 = (new_values - batch["returns"]) ** 2
        vl2 = (v_clipped - batch["returns"]) ** 2
        value_loss = 0.5 * torch.max(vl1, vl2)

        per_token = policy_loss + 0.5 * value_loss
        mask = batch["mask"].float()
        return (per_token * mask).sum() / mask.sum().clamp(min=1)

    def step(self, prompts):
        self.policy.eval()
        batch = self.rollout(prompts)
        self.policy.train()
        for _ in range(self.cfg.inner_epochs):
            loss = self.compute_loss(batch)
            self.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()) + list(self.value_head.parameters()), 1.0
            )
            self.optim.step()
        return loss.item(), batch["rewards"].mean().item()


# =========================================================================== #
# Run both, plot results
# =========================================================================== #
def run_comparison():
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = ["Count: 1 2 3", "List numbers:", "The digits are", "Numbers go"]

    print("=" * 70)
    print(f"Device: {device}  |  Model: {cfg.model_name}")
    print(f"Steps: {cfg.train_steps}  |  GRPO group_size: {cfg.group_size}  "
          f"|  PPO rollouts/step: {cfg.ppo_rollouts_per_step}")
    print("=" * 70)

    # ----- Train GRPO ----- #
    print("\n>>> Training GRPO (no critic)")
    torch.manual_seed(cfg.seed)
    grpo = GRPOTrainer(cfg, device)
    grpo_rewards = []
    for step in range(cfg.train_steps):
        loss, mean_r = grpo.step(prompts)
        grpo_rewards.append(mean_r)
        print(f"  step {step:3d} | loss {loss:+.4f} | reward {mean_r:.3f}")

    # ----- Train PPO ----- #
    print("\n>>> Training PPO (with critic)")
    torch.manual_seed(cfg.seed)
    ppo = PPOTrainer(cfg, device)
    ppo_rewards = []
    for step in range(cfg.train_steps):
        loss, mean_r = ppo.step(prompts)
        ppo_rewards.append(mean_r)
        print(f"  step {step:3d} | loss {loss:+.4f} | reward {mean_r:.3f}")

    # ----- Compare ----- #
    print("\n" + "=" * 70)
    print("KẾT QUẢ CUỐI:")
    print(f"  GRPO final mean reward: {grpo_rewards[-1]:.3f}")
    print(f"  PPO  final mean reward: {ppo_rewards[-1]:.3f}")

    n_policy = sum(p.numel() for p in grpo.policy.parameters())
    n_critic = sum(p.numel() for p in ppo.value_head.parameters())
    print(f"\n  Tham số:")
    print(f"    GRPO: {n_policy:,} (chỉ policy)")
    print(f"    PPO:  {n_policy + n_critic:,} (policy + critic head: +{n_critic:,})")

    # ----- Plot ----- #
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        plt.plot(grpo_rewards, label="GRPO (no critic)", linewidth=2)
        plt.plot(ppo_rewards,  label="PPO (with critic)", linewidth=2)
        plt.xlabel("Training step")
        plt.ylabel("Mean reward")
        plt.title("PPO vs GRPO — Same model, same reward, same compute budget")
        plt.legend()
        plt.grid(alpha=0.3)
        out = "./ppo_vs_grpo_curves.png"
        plt.savefig(out, dpi=120, bbox_inches="tight")
        print(f"\n  Đã lưu reward curve: {out}")
    except ImportError:
        print("  (Cài matplotlib để vẽ biểu đồ)")


if __name__ == "__main__":
    run_comparison()