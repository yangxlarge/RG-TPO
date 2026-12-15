"""Memory-efficient exact float32 sequence statistics over large-vocab LM heads.

Materializing full (B, L, V) float32 logits for Llama-3 (V=128,256) or Qwen3
(V=152,064) at L=2048 consumes ~1 GB per sequence just for a single logit tensor.

`compute_chunked_seq_stats` projects shifted hidden states through `lm_head` in
token chunks (default 512 tokens) wrapped in gradient checkpointing, reducing peak
logit VRAM by ~16x while remaining mathematically identical (to <1e-6 float32) to
`compute_full_logit_seq_stats`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class SequenceStats:
    """Exact per-sequence sufficient statistics computed over valid response tokens."""

    pbar: torch.Tensor             # (B,) arithmetic mean token prob: (1/T) sum_t p_t(y_t)
    avg_logp: torch.Tensor         # (B,) arithmetic mean log prob:   (1/T) sum_t log p_t(y_t)
    sum_logp: torch.Tensor         # (B,) sequence log prob:          sum_t log p_t(y_t)
    avg_purity: torch.Tensor       # (B,) mean Tsallis-2 purity:      (1/T) sum_t ||p_t||_2^2
    avg_shannon_ent: torch.Tensor  # (B,) detached mean Shannon ent:  (1/T) sum_t H(p_t)
    num_tokens: torch.Tensor       # (B,) valid response token count


def _token_stats_from_logits(
    logits_flat: torch.Tensor,
    labels_flat: torch.Tensor,
    need_purity_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact float32 (tok_p, tok_logp, tok_purity, tok_shannon) for valid tokens."""
    logits_f32 = logits_flat.float()
    log_p = F.log_softmax(logits_f32, dim=-1)
    p = log_p.exp()

    idx = labels_flat.unsqueeze(-1)
    tok_logp = log_p.gather(-1, idx).squeeze(-1)
    tok_p = p.gather(-1, idx).squeeze(-1)

    if need_purity_grad:
        tok_purity = (p * p).sum(dim=-1)
    else:
        with torch.no_grad():
            tok_purity = (p * p).sum(dim=-1)

    with torch.no_grad():
        tok_shannon = -(p * log_p).sum(dim=-1)

    return tok_p, tok_logp, tok_purity, tok_shannon


def compute_full_logit_seq_stats(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    need_purity_grad: bool = True,
    shift_labels: bool = True,
    ignore_index: int = -100,
) -> SequenceStats:
    """Exact reference implementation operating on full (B, L, V) logits."""
    if shift_labels:
        logits = logits[:, :-1, :]
        labels = labels[:, 1:]

    bsz, seq_len, vocab = logits.shape
    mask = labels != ignore_index
    safe_labels = labels.masked_fill(~mask, 0)

    flat_logits = logits.reshape(-1, vocab)
    flat_labels = safe_labels.reshape(-1)
    tok_p, tok_logp, tok_purity, tok_shannon = _token_stats_from_logits(
        flat_logits, flat_labels, need_purity_grad=need_purity_grad
    )

    m = mask.reshape(-1).float()
    tok_p = (tok_p * m).view(bsz, seq_len)
    tok_logp = (tok_logp * m).view(bsz, seq_len)
    tok_purity = (tok_purity * m).view(bsz, seq_len)
    tok_shannon = (tok_shannon * m).view(bsz, seq_len)

    num_tokens = mask.sum(dim=-1)
    denom = num_tokens.clamp(min=1).float()

    return SequenceStats(
        pbar=tok_p.sum(dim=-1) / denom,
        avg_logp=tok_logp.sum(dim=-1) / denom,
        sum_logp=tok_logp.sum(dim=-1),
        avg_purity=tok_purity.sum(dim=-1) / denom,
        avg_shannon_ent=tok_shannon.sum(dim=-1) / denom,
        num_tokens=num_tokens,
    )


def compute_chunked_seq_stats(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    labels: torch.Tensor,
    *,
    need_purity_grad: bool = True,
    shift_labels: bool = True,
    chunk_size: int = 512,
    use_checkpoint: bool = True,
    ignore_index: int = -100,
) -> SequenceStats:
    """Memory-efficient exact chunked LM-head projection + statistics.

    Projects ONLY valid (non-masked) response tokens in chunks of `chunk_size`,
    skipping prompt and padding tokens entirely for both speed and VRAM savings.
    """
    if shift_labels:
        hidden_states = hidden_states[:, :-1, :]
        labels = labels[:, 1:]

    bsz, seq_len, hidden_dim = hidden_states.shape
    device = hidden_states.device
    mask = labels != ignore_index
    num_tokens = mask.sum(dim=-1)
    denom = num_tokens.clamp(min=1).float()

    # Gather only valid response positions across the batch (skips prompt/pad completely!)
    batch_idx, _ = torch.nonzero(mask, as_tuple=True)
    valid_hidden = hidden_states[mask]  # (N_valid, H)
    valid_labels = labels[mask]         # (N_valid,)
    n_valid = valid_hidden.shape[0]

    if n_valid == 0:
        zeros = torch.zeros(bsz, device=device, dtype=torch.float32)
        return SequenceStats(
            pbar=zeros,
            avg_logp=zeros,
            sum_logp=zeros,
            avg_purity=zeros,
            avg_shannon_ent=zeros,
            num_tokens=num_tokens,
        )

    weight = lm_head.weight
    bias: Optional[torch.Tensor] = lm_head.bias

    def _chunk_fn(
        h_chunk: torch.Tensor,
        y_chunk: torch.Tensor,
        w: torch.Tensor,
        b: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_chunk = F.linear(h_chunk, w, b)
        return _token_stats_from_logits(
            logits_chunk, y_chunk, need_purity_grad=need_purity_grad
        )

    p_chunks = []
    logp_chunks = []
    purity_chunks = []
    shannon_chunks = []

    enable_ckpt = (
        use_checkpoint
        and torch.is_grad_enabled()
        and (valid_hidden.requires_grad or weight.requires_grad)
    )

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_c = valid_hidden[start:end]
        y_c = valid_labels[start:end]
        if enable_ckpt:
            if bias is None:
                tp, tlp, tpu, tsh = checkpoint(
                    lambda hc, yc, wt: _chunk_fn(hc, yc, wt, None),
                    h_c,
                    y_c,
                    weight,
                    use_reentrant=False,
                )
            else:
                tp, tlp, tpu, tsh = checkpoint(
                    _chunk_fn,
                    h_c,
                    y_c,
                    weight,
                    bias,
                    use_reentrant=False,
                )
        else:
            tp, tlp, tpu, tsh = _chunk_fn(h_c, y_c, weight, bias)
        p_chunks.append(tp)
        logp_chunks.append(tlp)
        purity_chunks.append(tpu)
        shannon_chunks.append(tsh)

    all_p = torch.cat(p_chunks, dim=0)
    all_logp = torch.cat(logp_chunks, dim=0)
    all_purity = torch.cat(purity_chunks, dim=0)
    all_shannon = torch.cat(shannon_chunks, dim=0)

    sum_p = torch.zeros(bsz, device=device, dtype=torch.float32).index_add(0, batch_idx, all_p)
    sum_logp = torch.zeros(bsz, device=device, dtype=torch.float32).index_add(0, batch_idx, all_logp)
    sum_purity = torch.zeros(bsz, device=device, dtype=torch.float32).index_add(0, batch_idx, all_purity)
    sum_shannon = torch.zeros(bsz, device=device, dtype=torch.float32).index_add(0, batch_idx, all_shannon)

    return SequenceStats(
        pbar=sum_p / denom,
        avg_logp=sum_logp / denom,
        sum_logp=sum_logp,
        avg_purity=sum_purity / denom,
        avg_shannon_ent=sum_shannon / denom,
        num_tokens=num_tokens,
    )
