"""RG-TPO: 1-Parameter Redescending Self-Gauged Tsallis Preference Optimization.

Unified, exact float32 offline LLM preference optimization library covering:
  - RG-TPO (Ours: reference-free, KL-free, sigmoid-free, 1-parameter)
  - Original DPO (reference-based KL + sigmoid)
  - SimPO (reference-free length-normalized log-prob + margin + sigmoid)
  - AlphaPO (reference-free alpha-shaped reward + margin + sigmoid)
"""

from .losses import (
    RGTPO_C0,
    alphapo_loss_and_stats,
    dpo_loss_and_stats,
    rg_tpo_loss_and_stats,
    simpo_loss_and_stats,
    unified_preference_loss_from_seq_stats,
)
from .modeling import (
    SequenceStats,
    compute_chunked_seq_stats,
    compute_full_logit_seq_stats,
)

__all__ = [
    "RGTPO_C0",
    "SequenceStats",
    "compute_chunked_seq_stats",
    "compute_full_logit_seq_stats",
    "rg_tpo_loss_and_stats",
    "dpo_loss_and_stats",
    "simpo_loss_and_stats",
    "alphapo_loss_and_stats",
    "unified_preference_loss_from_seq_stats",
]
