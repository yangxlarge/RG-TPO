#!/usr/bin/env python3
"""Controlled multi-epoch softmax-dynamics X-Ray benchmark (CPU/GPU, ~5 seconds).

Simulates realistic offline LLM preference optimization pathologies under shared
neural representations & constant-LR AdamW:
  1. Shared bottleneck representations (triggers Likelihood Displacement)
  2. 20% noisy/flipped preference labels (triggers Convex Noise-Amplification Barrier)
  3. Mixed easy + hard off-policy prompts (triggers SimPER winner starvation)
  4. Long-horizon 400-step multi-epoch training (triggers Softmax Squeezing & Entropy Collapse)

Compares: Original DPO, SimPO, AlphaPO, SimPER, and RG-TPO (Ours).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rg_tpo.losses import unified_preference_loss_from_seq_stats
from rg_tpo.modeling import compute_full_logit_seq_stats


class ToyPolicy(nn.Module):
    """Shared-representation contextual categorical LLM toy model."""

    def __init__(self, n_prompts: int, d_hidden: int = 32, vocab: int = 32, seq_len: int = 8) -> None:
        super().__init__()
        self.prompt_emb = nn.Embedding(n_prompts, d_hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_hidden) * 0.1)
        self.net = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, vocab),
        )

    def forward(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        h = self.prompt_emb(prompt_ids).unsqueeze(1) + self.pos_emb
        return self.net(h)  # (B, L, V)


def build_synthetic_dataset(n_prompts: int = 200, seq_len: int = 8, vocab: int = 32, noise_rate: float = 0.20, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    # True preferred token sequence & dispreferred token sequence (with 50% shared prefix!)
    y_true_w = torch.randint(0, vocab, (n_prompts, seq_len), generator=g)
    y_true_l = y_true_w.clone()
    y_true_l[:, seq_len // 2 :] = (y_true_w[:, seq_len // 2 :] + torch.randint(1, vocab, (n_prompts, seq_len // 2), generator=g)) % vocab

    # Observed training labels with 20% label flips
    is_noisy = torch.rand(n_prompts, generator=g) < noise_rate
    y_obs_w = torch.where(is_noisy.unsqueeze(1), y_true_l, y_true_w)
    y_obs_l = torch.where(is_noisy.unsqueeze(1), y_true_w, y_true_l)
    return torch.arange(n_prompts), y_obs_w, y_obs_l, y_true_w, y_true_l


def run_method(method: str, base_state: dict, data, steps: int = 400, lr: float = 3e-3):
    prompt_ids, y_obs_w, y_obs_l, y_true_w, y_true_l = data
    n_prompts, seq_len = y_obs_w.shape
    vocab = 32

    model = ToyPolicy(n_prompts, d_hidden=32, vocab=vocab, seq_len=seq_len)
    model.load_state_dict(base_state)
    ref_model = ToyPolicy(n_prompts, d_hidden=32, vocab=vocab, seq_len=seq_len)
    ref_model.load_state_dict(base_state)
    ref_model.eval()

    with torch.no_grad():
        ref_logits = ref_model(prompt_ids)
        ref_sw = compute_full_logit_seq_stats(ref_logits, y_obs_w, need_purity_grad=False, shift_labels=False)
        ref_sl = compute_full_logit_seq_stats(ref_logits, y_obs_l, need_purity_grad=False, shift_labels=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for step in range(1, steps + 1):
        logits = model(prompt_ids)
        sw = compute_full_logit_seq_stats(logits, y_obs_w, need_purity_grad=(method == "rg_tpo"), shift_labels=False)
        sl = compute_full_logit_seq_stats(logits, y_obs_l, need_purity_grad=False, shift_labels=False)

        if method == "simper":
            loss = (sl.avg_logp.exp() - sw.avg_logp.exp()).mean()
        elif method == "dpo":
            loss, _ = unified_preference_loss_from_seq_stats(
                "dpo", sw, sl, beta=0.1, ref_sum_logp_w=ref_sw.sum_logp, ref_sum_logp_l=ref_sl.sum_logp
            )
        elif method == "simpo":
            loss, _ = unified_preference_loss_from_seq_stats("simpo", sw, sl, beta=2.5, gamma_beta_ratio=0.55)
        elif method == "alphapo":
            loss, _ = unified_preference_loss_from_seq_stats("alphapo", sw, sl, beta=2.5, gamma_beta_ratio=0.55, alpha=0.05)
        elif method == "rg_tpo":
            loss, _ = unified_preference_loss_from_seq_stats("rg_tpo", sw, sl, tau=0.50)
        else:
            raise ValueError(method)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    with torch.no_grad():
        logits = model(prompt_ids)
        tw = compute_full_logit_seq_stats(logits, y_true_w, need_purity_grad=False, shift_labels=False)
        tl = compute_full_logit_seq_stats(logits, y_true_l, need_purity_grad=False, shift_labels=False)
        clean_acc = (tw.avg_logp > tl.avg_logp).float().mean().item()
        ent_shannon = tw.avg_shannon_ent.mean().item()
        ent_tsallis = (0.5 * (1.0 - tw.avg_purity)).mean().item()
        return {
            "clean_acc": clean_acc,
            "true_pw": tw.pbar.mean().item(),
            "true_pl": tl.pbar.mean().item(),
            "shannon_ent": ent_shannon,
            "tsallis_ent": ent_tsallis,
        }


def main() -> None:
    torch.manual_seed(0)
    data = build_synthetic_dataset(n_prompts=200, seq_len=8, vocab=32, noise_rate=0.20, seed=42)
    prompt_ids, _, _, y_true_w, _ = data

    # Pre-train a realistic noisy SFT base checkpoint (slightly favors true winner, healthy entropy)
    base = ToyPolicy(200, d_hidden=32, vocab=32, seq_len=8)
    opt = torch.optim.AdamW(base.parameters(), lr=5e-3)
    for _ in range(40):
        logits = base(prompt_ids)
        loss = F.cross_entropy(logits.reshape(-1, 32), y_true_w.reshape(-1), label_smoothing=0.25)
        opt.zero_grad(); loss.backward(); opt.step()
    base_state = {k: v.detach().clone() for k, v in base.state_dict().items()}

    print("=== Toy Multi-Epoch Softmax Dynamics X-Ray (20% Label Flips, 400 Steps Constant-LR AdamW) ===")
    print(f"{'Method':<10} | {'CleanAcc':>8} | {'True_pw':>7} | {'True_pl':>7} | {'ShannonH':>8} | {'TsallisH':>8}")
    print("-" * 64)
    for m in ["dpo", "simpo", "alphapo", "simper", "rg_tpo"]:
        res = run_method(m, base_state, data, steps=400, lr=3e-3)
        print(
            f"{m:<10} | {res['clean_acc']*100:7.2f}% | {res['true_pw']:7.4f} | "
            f"{res['true_pl']:7.4f} | {res['shannon_ent']:8.4f} | {res['tsallis_ent']:8.4f}"
        )


if __name__ == "__main__":
    main()
