"""Exact float32 offline preference optimization objectives for LLMs.

Implements four strictly controlled objectives sharing the exact same per-sequence
sufficient statistics interface so all comparisons (Original DPO, SimPO, AlphaPO,
and RG-GPO / RG-TPO v2) are 100% apples-to-apples:

1. RG-GPO (Ours — 1-Parameter Self-Gauged Redescending Geometric-Probability Optimization,
   invoked via loss_type="rg_tpo" or "rg_gpo"):
   Zero reference model, zero KL, zero -log(sigma), single dimensionless hyperparameter tau (default 1.0):
       q_i^2   = exp(2 * avg_logp_i)                 (squared inverse perplexity)
       s_pair  = 0.5 * sg(q_w^2 + q_l^2)             (self-gauged Riemannian pair metric; strictly in [0.5, 1.0] after l_max shift)
       m_tilde = (q_w^2 - q_l^2) / s_pair            == 2 * tanh(avg_logp_w - avg_logp_l) in (-2, +2)
       u_+     = relu(tau - m_tilde)                 (compact-support margin deficit; exact 0 once Delta >= arctanh(tau/2))
       L       = 0.5 * tau^2 * (1 - exp(-0.5 * (u_+ / tau)^2))   (one-sided Welsch redescending potential)

   Exact gradient identity:
       grad L = -u_+ * exp(-0.5 * (u_+/tau)^2) * 2 * [ (grad avg_logp_w - grad avg_logp_l)
                                                       + tanh(Delta) * (grad avg_logp_w + grad avg_logp_l) ]
   Properties:
     (1) Pure log-prob token geometry (e_y - p): deterministic syntax & EOS tokens (p->1) get O(1-p)->0 perturbation.
     (2) Exact prompt difficulty scale invariance: depends only on Delta = avg_logp_w - avg_logp_l (never penalizes hard prompts).
     (3) Self-activated anti-Likelihood-Displacement restoring force +tanh(Delta)*(grad_w + grad_l) (up to 3:1 winner/loser ratio).
     (4) Exact compact-support stationary manifold (u_+ == 0) at Delta >= arctanh(tau/2) (~0.549 for tau=1.0).
     (5) Super-exponential redescending rejection of mislabeled outliers (m_tilde << 0).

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

RGTPO_C0: float = math.cosh(0.5) ** 2  # retained for backwards import compatibility
WELSCH_PEAK_FACTOR: float = math.exp(-0.5)  # peak of x * exp(-0.5 * x^2) at x = 1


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
    # RG-GPO / RG-TPO single hyperparameter
    tau: float = 1.0,
    eps0: float = 1e-6,
    # DPO / SimPO / AlphaPO hyperparameters
    beta: float = 0.01,
    gamma_beta_ratio: float = 0.55,
    alpha: float = 0.25,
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
        s_pair_diag = (0.5 * (pbar_w + pbar_l)).clamp(min=1e-3)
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

    if lt in ("rg_tpo", "rg_gpo"):
        if not (0.0 < tau < 2.0):
            raise ValueError(f"RG-GPO requires 0 < tau < 2, got {tau}")

        # Overflow/underflow-proof log-shifted squared inverse-perplexity gauge:
        # s_pair is strictly bounded in [0.5, 1.0] for ALL possible log-probs!
        l_max = torch.maximum(avg_logp_w, avg_logp_l).detach()
        qw2 = torch.exp((2.0 * (avg_logp_w - l_max)).clamp(min=-40.0, max=0.0))
        ql2 = torch.exp((2.0 * (avg_logp_l - l_max)).clamp(min=-40.0, max=0.0))
        s_pair = (0.5 * (qw2 + ql2)).detach().clamp(min=max(eps0, 1e-6))
        m_tilde = (qw2 - ql2) / s_pair  # exact value == 2 * tanh(avg_logp_w - avg_logp_l) in (-2, +2)

        # One-sided Welsch redescending potential: exact 0 gradient for m_tilde >= tau
        u = F.relu(tau - m_tilde)
        u_norm = u / tau
        per_pair_loss = 0.5 * (tau * tau) * (1.0 - torch.exp(-0.5 * (u_norm * u_norm)))
        loss = per_pair_loss.mean()

        with torch.no_grad():
            delta = avg_logp_w - avg_logp_l
            # Normalized bell weight in [0, 1]: equals 1.000 at tie (m_tilde == 0, u_norm == 1)
            wp_norm = (u_norm * torch.exp(-0.5 * (u_norm * u_norm))) / WELSCH_PEAK_FACTOR
            sig_pos = torch.sigmoid(2.0 * delta)
            metrics = {
                "loss/total": loss.item(),
                "rgtpo/m_tilde": m_tilde.mean().item(),
                "rgtpo/delta_mean": delta.mean().item(),
                "rgtpo/w_p_mean": wp_norm.mean().item(),
                "rgtpo/s_pair_mean": s_pair.mean().item(),
                "rgtpo/win_weight_frac": sig_pos.mean().item(),
                "rgtpo/sat_frac": (m_tilde >= tau).float().mean().item(),
                "rgtpo/rej_frac": (m_tilde < -tau).float().mean().item(),
                "rgtpo/active_bell_frac": (
                    (m_tilde >= -tau) & (m_tilde < tau)
                ).float().mean().item(),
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

    raise ValueError(f"Unsupported loss_type={loss_type!r}. Expected one of: rg_tpo, rg_gpo, dpo, simpo, alphapo.")


def rg_tpo_loss_and_stats(
    logits_w: torch.Tensor,
    labels_w: torch.Tensor,
    logits_l: torch.Tensor,
    labels_l: torch.Tensor,
    tau: float = 1.0,
    eps0: float = 1e-6,
    shift_labels: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standalone drop-in RG-GPO/RG-TPO loss directly from (logits, labels)."""
    sw = compute_full_logit_seq_stats(logits_w, labels_w, need_purity_grad=False, shift_labels=shift_labels)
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
    beta: float = 10.0,
    gamma_beta_ratio: float = 0.3,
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
    beta: float = 10.0,
    gamma_beta_ratio: float = 0.3,
    alpha: float = 0.25,
    shift_labels: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standalone AlphaPO loss directly from (logits, labels)."""
    sw = compute_full_logit_seq_stats(logits_w, labels_w, need_purity_grad=False, shift_labels=shift_labels)
    sl = compute_full_logit_seq_stats(logits_l, labels_l, need_purity_grad=False, shift_labels=shift_labels)
    return unified_preference_loss_from_seq_stats(
        "alphapo", sw, sl, beta=beta, gamma_beta_ratio=gamma_beta_ratio, alpha=alpha
    )
