"""Exact float32 offline preference optimization objectives for LLMs.

Implements four strictly controlled objectives sharing the exact same per-sequence
sufficient statistics interface so all comparisons (Original DPO, SimPO, AlphaPO,
and RG-TPO) are 100% apples-to-apples:

1. RG-TPO (Ours):
   1-parameter (tau, default 0.50), reference-free, KL-free, sigmoid-free,
   C^infty-smooth objective derived from Tsallis-2 proper scoring geometry:
       L_RG-TPO = 0.5 * [ c0 * tau * (1 - tanh(m_tilde / tau - 0.5)) + A_win ]
   where:
       pbar_i  = (1 / |y_i|) * sum_t p_theta(y_{i,t} | h_{i,t})
       s_pair  = max(0.5 * sg(pbar_w + pbar_l), eps0)
       m_tilde = (pbar_w - pbar_l) / s_pair   in (-2, +2)
       c0      = cosh(0.5)^2 ~= 1.271540337...
       eta     = 1 + tau / 4                  (interior entropy equilibrium p* ~= 1/sqrt(eta))
       A_win   = (1 / |y_w|) * sum_t [ -log p_theta(y_{w,t}) + 0.5 * eta * (||p_t||_2^2 - 1) ]

2. Original DPO (Rafailov et al., NeurIPS 2023):
       L_DPO = -log sigma( beta * ((sum_logp_w - ref_sum_logp_w) - (sum_logp_l - ref_sum_logp_l)) )

3. SimPO (Meng et al., NeurIPS 2024):
       L_SimPO = -log sigma( beta * (avg_logp_w - avg_logp_l - gamma_beta_ratio) )

4. AlphaPO (ICML 2025):
       r_alpha(avg_logp) = (1 - exp(-alpha * avg_logp)) / alpha   (-> avg_logp as alpha -> 0)
       L_AlphaPO = -log sigma( beta * (r_alpha(avg_logp_w) - r_alpha(avg_logp_l) - gamma_beta_ratio) )
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .modeling import SequenceStats, compute_full_logit_seq_stats

RGTPO_C0: float = math.cosh(0.5) ** 2  # 1.2715403373790555


def _alpha_reward(avg_logp: torch.Tensor, alpha: float) -> torch.Tensor:
    """Numerically stable AlphaPO reward transform r_alpha(x) = (1 - exp(-alpha * x)) / alpha.

    Smoothly converges to x as alpha -> 0 (recovering exact SimPO).
    Clamps exponent argument to prevent float32 overflow on extreme outliers.
    """
    if abs(alpha) < 1e-6:
        return avg_logp
    arg = (-alpha * avg_logp).clamp(min=-40.0, max=40.0)
    return -torch.expm1(arg) / alpha


def unified_preference_loss_from_seq_stats(
    loss_type: str,
    stats_w: SequenceStats,
    stats_l: SequenceStats,
    *,
    # RG-TPO single hyperparameter
    tau: float = 0.50,
    eps0: float = 1e-3,
    # DPO / SimPO / AlphaPO hyperparameters
    beta: float = 0.01,
    gamma_beta_ratio: float = 0.55,
    alpha: float = 0.01,
    # Reference log-probs (used ONLY by Original DPO)
    ref_sum_logp_w: Optional[torch.Tensor] = None,
    ref_sum_logp_l: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute scalar loss and rich diagnostic telemetry from per-sequence stats.

    All computations run in float32 for numerical exactness.
    """
    lt = loss_type.lower().strip()

    pbar_w = stats_w.pbar.float()
    pbar_l = stats_l.pbar.float()
    avg_logp_w = stats_w.avg_logp.float()
    avg_logp_l = stats_l.avg_logp.float()
    sum_logp_w = stats_w.sum_logp.float()
    sum_logp_l = stats_l.sum_logp.float()
    purity_w = stats_w.avg_purity.float()
    purity_l = stats_l.avg_purity.float()
    shannon_w = stats_w.avg_shannon_ent.float()
    shannon_l = stats_l.avg_shannon_ent.float()

    # Common diagnostics across ALL methods (apples-to-apples telemetry)
    with torch.no_grad():
        s_pair_diag = (0.5 * (pbar_w + pbar_l)).clamp(min=eps0)
        m_tilde_diag = (pbar_w - pbar_l) / s_pair_diag
        common_metrics: Dict[str, float] = {
            "telemetry/pbar_w": pbar_w.mean().item(),
            "telemetry/pbar_l": pbar_l.mean().item(),
            "telemetry/avg_logp_w": avg_logp_w.mean().item(),
            "telemetry/avg_logp_l": avg_logp_l.mean().item(),
            "telemetry/len_w": stats_w.num_tokens.float().mean().item(),
            "telemetry/len_l": stats_l.num_tokens.float().mean().item(),
            "telemetry/m_tilde": m_tilde_diag.mean().item(),
            "telemetry/p_acc": (pbar_w > pbar_l).float().mean().item(),
            "telemetry/logp_acc": (avg_logp_w > avg_logp_l).float().mean().item(),
            "telemetry/tsallis_ent_w": (0.5 * (1.0 - purity_w)).mean().item(),
            "telemetry/tsallis_ent_l": (0.5 * (1.0 - purity_l)).mean().item(),
            "telemetry/shannon_ent_w": shannon_w.mean().item(),
            "telemetry/shannon_ent_l": shannon_l.mean().item(),
        }

    if lt == "rg_tpo":
        if tau <= 0.0:
            raise ValueError(f"RG-TPO requires tau > 0, got {tau}")
        if eps0 <= 0.0:
            raise ValueError(f"RG-TPO requires eps0 > 0, got {eps0}")

        eta = 1.0 + 0.25 * tau
        s_pair = (0.5 * (pbar_w + pbar_l)).detach().clamp(min=eps0)
        m_tilde = (pbar_w - pbar_l) / s_pair

        u = m_tilde / tau - 0.5
        loss_pref = RGTPO_C0 * tau * (1.0 - torch.tanh(u))

        # Critical Tsallis-2 Winner Manifold Anchor:
        # (1/|y_w|) sum_t [ -log p_t(y_{w,t}) + 0.5 * eta * (||p_t||_2^2 - 1) ]
        # Note: -avg_logp_w == mean_t(-log p_t(y_{w,t})), purity_w == mean_t(||p_t||_2^2).
        anchor_w = -avg_logp_w + 0.5 * eta * (purity_w - 1.0)

        per_pair_loss = 0.5 * (loss_pref + anchor_w)
        loss = per_pair_loss.mean()

        with torch.no_grad():
            sech_u = 1.0 / torch.cosh(u.clamp(min=-20.0, max=20.0))
            wp = RGTPO_C0 * (sech_u * sech_u)
            metrics = {
                "loss/total": loss.item(),
                "loss/pref": loss_pref.mean().item(),
                "loss/anchor_w": anchor_w.mean().item(),
                "rgtpo/w_p_mean": wp.mean().item(),
                "rgtpo/s_pair_mean": s_pair.mean().item(),
                "rgtpo/sat_frac": (m_tilde > 1.5 * tau).float().mean().item(),
                "rgtpo/rej_frac": (m_tilde < -0.5 * tau).float().mean().item(),
                "rgtpo/active_bell_frac": (
                    (m_tilde >= -0.5 * tau) & (m_tilde <= 1.5 * tau)
                ).float().mean().item(),
                "rgtpo/eta": eta,
                **common_metrics,
            }
        return loss, metrics

    if lt == "dpo":
        if ref_sum_logp_w is None or ref_sum_logp_l is None:
            raise ValueError("Original DPO requires ref_sum_logp_w and ref_sum_logp_l.")
        logratio_w = sum_logp_w - ref_sum_logp_w.float().detach()
        logratio_l = sum_logp_l - ref_sum_logp_l.float().detach()
        logits_diff = beta * (logratio_w - logratio_l)
        loss = F.softplus(-logits_diff).mean()

        with torch.no_grad():
            reward_w = beta * logratio_w
            reward_l = beta * logratio_l
            metrics = {
                "loss/total": loss.item(),
                "dpo/reward_w": reward_w.mean().item(),
                "dpo/reward_l": reward_l.mean().item(),
                "dpo/margin": (reward_w - reward_l).mean().item(),
                "dpo/implicit_acc": (reward_w > reward_l).float().mean().item(),
                **common_metrics,
            }
        return loss, metrics

    if lt == "simpo":
        margin = avg_logp_w - avg_logp_l
        logits_diff = beta * (margin - gamma_beta_ratio)
        loss = F.softplus(-logits_diff).mean()

        with torch.no_grad():
            metrics = {
                "loss/total": loss.item(),
                "simpo/reward_w": (beta * avg_logp_w).mean().item(),
                "simpo/reward_l": (beta * avg_logp_l).mean().item(),
                "simpo/margin": (beta * margin).mean().item(),
                "simpo/implicit_acc": (avg_logp_w > avg_logp_l).float().mean().item(),
                **common_metrics,
            }
        return loss, metrics

    if lt == "alphapo":
        r_w = _alpha_reward(avg_logp_w, alpha)
        r_l = _alpha_reward(avg_logp_l, alpha)
        margin = r_w - r_l
        logits_diff = beta * (margin - gamma_beta_ratio)
        loss = F.softplus(-logits_diff).mean()

        with torch.no_grad():
            metrics = {
                "loss/total": loss.item(),
                "alphapo/reward_w": (beta * r_w).mean().item(),
                "alphapo/reward_l": (beta * r_l).mean().item(),
                "alphapo/margin": (beta * margin).mean().item(),
                "alphapo/implicit_acc": (r_w > r_l).float().mean().item(),
                **common_metrics,
            }
        return loss, metrics

    raise ValueError(f"Unsupported loss_type={loss_type!r}. Expected one of: rg_tpo, dpo, simpo, alphapo.")


def rg_tpo_loss_and_stats(
    logits_w: torch.Tensor,
    labels_w: torch.Tensor,
    logits_l: torch.Tensor,
    labels_l: torch.Tensor,
    tau: float = 0.50,
    eps0: float = 1e-3,
    shift_labels: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standalone drop-in RG-TPO loss directly from (logits, labels)."""
    sw = compute_full_logit_seq_stats(logits_w, labels_w, need_purity_grad=True, shift_labels=shift_labels)
    sl = compute_full_logit_seq_stats(logits_l, labels_l, need_purity_grad=False, shift_labels=shift_labels)
    return unified_preference_loss_from_seq_stats("rg_tpo", sw, sl, tau=tau, eps0=eps0)


def dpo_loss_and_stats(
    logits_w: torch.Tensor,
    labels_w: torch.Tensor,
    logits_l: torch.Tensor,
    labels_l: torch.Tensor,
    ref_sum_logp_w: torch.Tensor,
    ref_sum_logp_l: torch.Tensor,
    beta: float = 0.01,
    shift_labels: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standalone Original DPO loss directly from (logits, labels, ref_sum_logp)."""
    sw = compute_full_logit_seq_stats(logits_w, labels_w, need_purity_grad=False, shift_labels=shift_labels)
    sl = compute_full_logit_seq_stats(logits_l, labels_l, need_purity_grad=False, shift_labels=shift_labels)
    return unified_preference_loss_from_seq_stats(
        "dpo", sw, sl, beta=beta, ref_sum_logp_w=ref_sum_logp_w, ref_sum_logp_l=ref_sum_logp_l
    )


def simpo_loss_and_stats(
    logits_w: torch.Tensor,
    labels_w: torch.Tensor,
    logits_l: torch.Tensor,
    labels_l: torch.Tensor,
    beta: float = 2.5,
    gamma_beta_ratio: float = 0.55,
    shift_labels: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standalone SimPO loss directly from (logits, labels)."""
    sw = compute_full_logit_seq_stats(logits_w, labels_w, need_purity_grad=False, shift_labels=shift_labels)
    sl = compute_full_logit_seq_stats(logits_l, labels_l, need_purity_grad=False, shift_labels=shift_labels)
    return unified_preference_loss_from_seq_stats(
        "simpo", sw, sl, beta=beta, gamma_beta_ratio=gamma_beta_ratio
    )


def alphapo_loss_and_stats(
    logits_w: torch.Tensor,
    labels_w: torch.Tensor,
    logits_l: torch.Tensor,
    labels_l: torch.Tensor,
    beta: float = 2.5,
    gamma_beta_ratio: float = 0.55,
    alpha: float = 0.01,
    shift_labels: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standalone AlphaPO loss directly from (logits, labels)."""
    sw = compute_full_logit_seq_stats(logits_w, labels_w, need_purity_grad=False, shift_labels=shift_labels)
    sl = compute_full_logit_seq_stats(logits_l, labels_l, need_purity_grad=False, shift_labels=shift_labels)
    return unified_preference_loss_from_seq_stats(
        "alphapo", sw, sl, beta=beta, gamma_beta_ratio=gamma_beta_ratio, alpha=alpha
    )
