#!/usr/bin/env python3
"""Unified multi-GPU offline LLM preference optimization trainer.

Supports strictly apples-to-apples comparison across:
  - rg_tpo  (Ours: 1-parameter, reference-free, KL-free, sigmoid-free)
  - dpo     (Original DPO: loads frozen reference model)
  - simpo   (Reference-free length-normalized log-prob + margin)
  - alphapo (Reference-free alpha-shaped reward + margin)

Uses HuggingFace Accelerate + DeepSpeed ZeRO-2/3 and our memory-efficient exact
chunked LM-head projection (`compute_chunked_seq_stats`), saving ~16x peak logit
VRAM and ~45-50% total VRAM for reference-free methods.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_constant_schedule_with_warmup,
)

from rg_tpo.data import PreferenceDataCollator, PreprocessedPreferenceDataset
from rg_tpo.losses import unified_preference_loss_from_seq_stats
from rg_tpo.modeling import SequenceStats, compute_chunked_seq_stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Offline LLM Preference Optimization Trainer")

    # Model & Data
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--train_jsonl", type=str, required=True)
    p.add_argument("--val_jsonl", type=str, default="")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--max_prompt_length", type=int, default=1800)
    p.add_argument("--flip_noise_rate", type=float, default=0.0, help="Synthetic label flip rate for noise stress tests.")

    # Method & Loss Hyperparameters
    p.add_argument(
        "--loss_type",
        type=str,
        default="rg_tpo",
        choices=["rg_tpo", "mupo", "eppo", "tfpo", "aeppo", "hdbpo", "dbpo", "rg_gpo", "dpo", "simpo", "alphapo"],
    )
    p.add_argument("--tau", type=float, default=0.05, help="mu-PO (alpha) / RG-TPO single hyperparameter.")
    p.add_argument("--eps0", type=float, default=1e-6, help="RG-GPO gauge floor.")
    p.add_argument("--beta", type=float, default=2.5, help="DPO/SimPO/AlphaPO beta.")
    p.add_argument("--gamma_beta_ratio", type=float, default=0.55, help="SimPO/AlphaPO target margin ratio gamma/beta.")
    p.add_argument("--alpha", type=float, default=0.01, help="AlphaPO reward shape parameter.")

    # Optimization
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--per_device_eval_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=8e-7)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1, help="If > 0, overrides num_train_epochs.")
    p.add_argument(
        "--run_forever",
        action="store_true",
        default=False,
        help="Run indefinitely across epochs until manually stopped (requires --lr_scheduler_type constant).",
    )
    p.add_argument("--lr_scheduler_type", type=str, default="cosine", choices=["cosine", "constant"])
    p.add_argument("--warmup_ratio", type=float, default=0.10)
    p.add_argument(
        "--warmup_steps",
        type=int,
        default=-1,
        help="If >= 0, explicit warmup steps (overrides warmup_ratio). Recommended with --run_forever.",
    )
    p.add_argument("--seed", type=int, default=42)

    # Efficiency & Checkpointing
    p.add_argument("--lm_head_chunk_size", type=int, default=512)
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
    p.add_argument("--attn_implementation", type=str, default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_every_epoch", action="store_true", default=True)
    p.add_argument("--num_workers", type=int, default=4)

    return p.parse_args()


class PreferenceModelWrapper(nn.Module):
    """Wraps CausalLM so DeepSpeedEngine/DDP `__call__` executes the full chunked forward."""

    def __init__(self, causal_lm: nn.Module) -> None:
        super().__init__()
        self.causal_lm = causal_lm

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        *,
        need_purity_grad: bool = True,
        chunk_size: int = 512,
        mulaw_alpha: float = 0.05,
    ) -> SequenceStats:
        outputs = self.causal_lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return compute_chunked_seq_stats(
            outputs.last_hidden_state,
            self.causal_lm.lm_head,
            labels,
            need_purity_grad=need_purity_grad,
            shift_labels=True,
            chunk_size=chunk_size,
            mulaw_alpha=mulaw_alpha,
        )


def forward_pair_stats(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    need_purity_grad: bool,
    chunk_size: int,
    use_checkpoint: bool,
    mulaw_alpha: float = 0.05,
) -> tuple[SequenceStats, SequenceStats]:
    """Run 1x batched forward pass over [winners; losers] through wrapped engine."""
    del use_checkpoint
    bsz = input_ids.shape[0] // 2
    all_stats: SequenceStats = model(
        input_ids,
        attention_mask,
        labels,
        need_purity_grad=need_purity_grad,
        chunk_size=chunk_size,
        mulaw_alpha=mulaw_alpha,
    )
    stats_w = SequenceStats(
        pbar=all_stats.pbar[:bsz],
        avg_logp=all_stats.avg_logp[:bsz],
        sum_logp=all_stats.sum_logp[:bsz],
        avg_purity=all_stats.avg_purity[:bsz],
        avg_shannon_ent=all_stats.avg_shannon_ent[:bsz],
        num_tokens=all_stats.num_tokens[:bsz],
        avg_mulaw=all_stats.avg_mulaw[:bsz] if all_stats.avg_mulaw is not None else None,
    )
    stats_l = SequenceStats(
        pbar=all_stats.pbar[bsz:],
        avg_logp=all_stats.avg_logp[bsz:],
        sum_logp=all_stats.sum_logp[bsz:],
        avg_purity=all_stats.avg_purity[bsz:],
        avg_shannon_ent=all_stats.avg_shannon_ent[bsz:],
        num_tokens=all_stats.num_tokens[bsz:],
        avg_mulaw=all_stats.avg_mulaw[bsz:] if all_stats.avg_mulaw is not None else None,
    )
    return stats_w, stats_l


@torch.no_grad()
def evaluate_validation(
    model,
    ref_model,
    val_loader: DataLoader,
    accelerator: Accelerator,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.eval()
    acc_metrics: Dict[str, float] = {}
    n_batches = 0

    mulaw_alpha = args.tau if args.loss_type in ("rg_tpo", "mupo") else 0.05
    for batch in val_loader:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        stats_w, stats_l = forward_pair_stats(
            model,
            input_ids,
            attention_mask,
            labels,
            need_purity_grad=False,
            chunk_size=args.lm_head_chunk_size,
            use_checkpoint=False,
            mulaw_alpha=mulaw_alpha,
        )
        ref_w = ref_l = None
        if ref_model is not None:
            rsw, rsl = forward_pair_stats(
                ref_model,
                input_ids,
                attention_mask,
                labels,
                need_purity_grad=False,
                chunk_size=args.lm_head_chunk_size,
                use_checkpoint=False,
            )
            ref_w, ref_l = rsw.sum_logp, rsl.sum_logp

        _, m = unified_preference_loss_from_seq_stats(
            args.loss_type,
            stats_w,
            stats_l,
            tau=args.tau,
            eps0=args.eps0,
            beta=args.beta,
            gamma_beta_ratio=args.gamma_beta_ratio,
            alpha=args.alpha,
            ref_sum_logp_w=ref_w,
            ref_sum_logp_l=ref_l,
        )
        for k, v in m.items():
            acc_metrics[k] = acc_metrics.get(k, 0.0) + float(v)
        n_batches += 1

    model.train()
    if n_batches == 0:
        return {}
    keys = sorted(acc_metrics.keys())
    vec = torch.tensor([acc_metrics[k] / n_batches for k in keys], device=accelerator.device, dtype=torch.float64)
    vec = accelerator.reduce(vec, reduction="mean")
    return {f"val/{k}": float(vec[i].item()) for i, k in enumerate(keys)}


def save_checkpoint(
    accelerator: Accelerator,
    model,
    tokenizer,
    save_dir: Path,
    args: argparse.Namespace,
    global_step: int,
) -> None:
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    state_dict = accelerator.get_state_dict(model)
    if isinstance(unwrapped, PreferenceModelWrapper):
        unwrapped = unwrapped.causal_lm
        if state_dict is not None:
            prefix = "causal_lm."
            state_dict = {
                (k[len(prefix):] if k.startswith(prefix) else k): v
                for k, v in state_dict.items()
            }
    if accelerator.is_main_process:
        save_dir.mkdir(parents=True, exist_ok=True)
        unwrapped.save_pretrained(
            save_dir,
            is_main_process=True,
            save_function=accelerator.save,
            state_dict=state_dict,
            safe_serialization=True,
        )
        tokenizer.save_pretrained(save_dir)
        meta = {
            "global_step": global_step,
            "loss_type": args.loss_type,
            "tau": args.tau,
            "beta": args.beta,
            "gamma_beta_ratio": args.gamma_beta_ratio,
            "alpha": args.alpha,
            "learning_rate": args.learning_rate,
            "model_name_or_path": args.model_name_or_path,
        }
        (save_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    accelerator.wait_for_everyone()


def main() -> None:
    args = parse_args()
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="bf16",
    )
    set_seed(args.seed + accelerator.process_index)

    out_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    accelerator.wait_for_everyone()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = PreprocessedPreferenceDataset(
        args.train_jsonl,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        flip_noise_rate=args.flip_noise_rate,
        seed=args.seed,
    )
    collator = PreferenceDataCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collator,
    )

    val_loader: Optional[DataLoader] = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_ds = PreprocessedPreferenceDataset(
            args.val_jsonl,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.per_device_eval_batch_size,
            shuffle=False,
            num_workers=max(1, args.num_workers // 2),
            pin_memory=True,
            drop_last=False,
            collate_fn=collator,
        )

    accelerator.print(
        f"[RG-TPO Trainer] loss={args.loss_type} | model={args.model_name_or_path} | "
        f"train_pairs={len(train_ds)} | world_size={accelerator.num_processes} | "
        f"global_batch={args.per_device_train_batch_size * args.gradient_accumulation_steps * accelerator.num_processes}"
    )

    base_lm = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    base_lm.config.use_cache = False
    if args.gradient_checkpointing:
        base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PreferenceModelWrapper(base_lm)

    # Load frozen reference model ONLY for Original DPO (zero extra VRAM for RG-TPO / SimPO / AlphaPO!)
    ref_model = None
    if args.loss_type == "dpo":
        accelerator.print("[RG-TPO Trainer] Loading frozen reference model for Original DPO...")
        ref_lm = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation,
        )
        ref_lm.config.use_cache = False
        ref_lm.eval()
        for p in ref_lm.parameters():
            p.requires_grad_(False)
        ref_model = PreferenceModelWrapper(ref_lm)

    # Optimizer with standard no-weight-decay on biases & norms
    decay_params, nodecay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            nodecay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    # Prepare with Accelerate / DeepSpeed
    if val_loader is not None:
        model, optimizer, train_loader, val_loader = accelerator.prepare(
            model, optimizer, train_loader, val_loader
        )
    else:
        model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    if ref_model is not None:
        ref_model = ref_model.to(accelerator.device)

    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    if args.run_forever:
        if args.lr_scheduler_type != "constant":
            raise ValueError("--run_forever requires --lr_scheduler_type constant (cosine needs finite total_steps).")
        total_steps = 0  # sentinel for unlimited steps (manual stop)
        warmup_steps = (
            args.warmup_steps
            if args.warmup_steps >= 0
            else int(round(steps_per_epoch * args.warmup_ratio))
        )
        scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
        accelerator.print(
            f"[RG-TPO Trainer] Infinite run enabled (--run_forever) | steps_per_epoch={steps_per_epoch} | "
            f"warmup_steps={warmup_steps} | lr_scheduler=constant | save_steps={args.save_steps}"
        )
    else:
        total_steps = args.max_steps if args.max_steps > 0 else int(math.ceil(steps_per_epoch * args.num_train_epochs))
        warmup_steps = args.warmup_steps if args.warmup_steps >= 0 else int(total_steps * args.warmup_ratio)
        if args.lr_scheduler_type == "cosine":
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        else:
            scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)

    telemetry_path = out_dir / "telemetry.jsonl"
    need_purity_grad = False  # RG-GPO operates purely in length-normalized log-prob geometry (zero purity repulsion)

    global_step = 0
    accum_metrics: Dict[str, float] = {}
    accum_count = 0
    t_step_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    # Optional step-0 validation baseline
    if val_loader is not None:
        val_m = evaluate_validation(model, ref_model, val_loader, accelerator, args)
        if accelerator.is_main_process and val_m:
            rec = {"step": 0, "epoch": 0.0, **val_m}
            with telemetry_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            accelerator.print(
                f"[Step 0 Val] loss={val_m.get('val/loss/total', 0):.4f} "
                f"p_acc={val_m.get('val/telemetry/p_acc', 0):.3f} "
                f"logp_acc={val_m.get('val/telemetry/logp_acc', 0):.3f} "
                f"ent_w={val_m.get('val/telemetry/tsallis_ent_w', 0):.4f}"
            )

    model.train()
    last_saved_step = -1
    num_epochs_int = None if args.run_forever else max(1, math.ceil(total_steps / max(1, steps_per_epoch)))
    epoch = 0
    while num_epochs_int is None or epoch < num_epochs_int:
        if hasattr(train_loader, "set_epoch"):
            train_loader.set_epoch(epoch)
        elif hasattr(getattr(train_loader, "sampler", None), "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        for micro_step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                labels = batch["labels"]

                mulaw_alpha = args.tau if args.loss_type in ("rg_tpo", "mupo") else 0.05
                stats_w, stats_l = forward_pair_stats(
                    model,
                    input_ids,
                    attention_mask,
                    labels,
                    need_purity_grad=need_purity_grad,
                    chunk_size=args.lm_head_chunk_size,
                    use_checkpoint=args.gradient_checkpointing,
                    mulaw_alpha=mulaw_alpha,
                )

                ref_w = ref_l = None
                if ref_model is not None:
                    with torch.no_grad():
                        rsw, rsl = forward_pair_stats(
                            ref_model,
                            input_ids,
                            attention_mask,
                            labels,
                            need_purity_grad=False,
                            chunk_size=args.lm_head_chunk_size,
                            use_checkpoint=False,
                        )
                        ref_w, ref_l = rsw.sum_logp, rsl.sum_logp

                loss, metrics = unified_preference_loss_from_seq_stats(
                    args.loss_type,
                    stats_w,
                    stats_l,
                    tau=args.tau,
                    eps0=args.eps0,
                    beta=args.beta,
                    gamma_beta_ratio=args.gamma_beta_ratio,
                    alpha=args.alpha,
                    ref_sum_logp_w=ref_w,
                    ref_sum_logp_l=ref_l,
                )

                accelerator.backward(loss)

                for k, v in metrics.items():
                    accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v)
                accum_count += 1

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    is_final_step = (not args.run_forever) and (global_step == total_steps)
                    if global_step % args.logging_steps == 0 or global_step == 1 or is_final_step:
                        dt = max(time.time() - t_step_start, 1e-6)
                        keys = sorted(accum_metrics.keys())
                        vec = torch.tensor(
                            [accum_metrics[k] / max(1, accum_count) for k in keys],
                            device=accelerator.device,
                            dtype=torch.float64,
                        )
                        vec = accelerator.reduce(vec, reduction="mean")
                        avg_m = {k: float(vec[i].item()) for i, k in enumerate(keys)}
                        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                        cur_lr = float(scheduler.get_last_lr()[0])
                        gn = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                        ep_float = global_step / max(1, steps_per_epoch)

                        if accelerator.is_main_process:
                            rec = {
                                "step": global_step,
                                "epoch": round(ep_float, 4),
                                "lr": cur_lr,
                                "grad_norm": gn,
                                "sec_per_log": round(dt, 3),
                                "peak_vram_gb": round(peak_gb, 2),
                                **avg_m,
                            }
                            with telemetry_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec) + "\n")
                            extra = ""
                            if args.loss_type in ("rg_tpo", "mupo"):
                                extra = (
                                    f" dmu={avg_m.get('rgtpo/delta_mulaw', 0):+.3f}"
                                    f" muw={avg_m.get('rgtpo/mulaw_w', 0):.3f}"
                                    f" wp={avg_m.get('rgtpo/w_p_mean', 0):.3f}"
                                    f" w/l={avg_m.get('rgtpo/win_loser_ratio', 0):.2f}"
                                    f" sat={avg_m.get('rgtpo/sat_frac', 0):.2f}"
                                )
                            elif args.loss_type in ("eppo", "tfpo", "aeppo", "hdbpo", "rg_gpo", "dbpo"):
                                extra = (
                                    f" wp={avg_m.get('rgtpo/w_p_mean', 0):.3f}"
                                    f" w/l={avg_m.get('rgtpo/win_loser_ratio', 0):.2f}"
                                    f" xi={avg_m.get('rgtpo/aep_gap_mean', 0):+.2f}"
                                    f" wall={avg_m.get('rgtpo/aep_wall_frac', 0):.2f}"
                                    f" sat={avg_m.get('rgtpo/sat_frac', 0):.2f}"
                                )
                            step_tag = f"{global_step:05d}/inf" if args.run_forever else f"{global_step:04d}/{total_steps:04d}"
                            accelerator.print(
                                f"[Step {step_tag} | ep={ep_float:.2f}] "
                                f"loss={avg_m['loss/total']:.4f} m={avg_m['telemetry/m_tilde']:+.3f} "
                                f"pw={avg_m['telemetry/pbar_w']:.3f} pl={avg_m['telemetry/pbar_l']:.3f} "
                                f"ent_w={avg_m['telemetry/tsallis_ent_w']:.3f} ent_l={avg_m['telemetry/tsallis_ent_l']:.3f} "
                                f"gn={gn:.2f} lr={cur_lr:.2e} vram={peak_gb:.1f}GB{extra}"
                            )
                        accum_metrics = {}
                        accum_count = 0
                        t_step_start = time.time()

                    if val_loader is not None and args.eval_steps > 0 and global_step % args.eval_steps == 0:
                        val_m = evaluate_validation(model, ref_model, val_loader, accelerator, args)
                        if accelerator.is_main_process and val_m:
                            rec = {"step": global_step, "epoch": round(global_step / max(1, steps_per_epoch), 4), **val_m}
                            with telemetry_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec) + "\n")
                            accelerator.print(
                                f"[Val @ {global_step}] loss={val_m.get('val/loss/total', 0):.4f} "
                                f"p_acc={val_m.get('val/telemetry/p_acc', 0):.3f} "
                                f"logp_acc={val_m.get('val/telemetry/logp_acc', 0):.3f} "
                                f"pw={val_m.get('val/telemetry/pbar_w', 0):.3f} "
                                f"ent_l={val_m.get('val/telemetry/tsallis_ent_l', 0):.4f}"
                            )

                    if (
                        args.save_steps > 0
                        and global_step % args.save_steps == 0
                        and (args.run_forever or global_step < total_steps)
                    ):
                        save_checkpoint(
                            accelerator,
                            model,
                            tokenizer,
                            out_dir / f"checkpoint-step-{global_step:05d}",
                            args,
                            global_step,
                        )
                        last_saved_step = global_step

                    if (not args.run_forever) and global_step >= total_steps:
                        break

        if (
            args.save_every_epoch
            and global_step != last_saved_step
            and (args.run_forever or global_step < total_steps)
        ):
            save_checkpoint(
                accelerator,
                model,
                tokenizer,
                out_dir / f"checkpoint-epoch-{epoch + 1}-step-{global_step:05d}",
                args,
                global_step,
            )
            last_saved_step = global_step
        if (not args.run_forever) and global_step >= total_steps:
            break
        epoch += 1

    save_checkpoint(accelerator, model, tokenizer, out_dir / "final", args, global_step)
    accelerator.print(f"[RG-TPO Trainer] Finished {global_step} steps. Saved final checkpoint to {out_dir / 'final'}")


if __name__ == "__main__":
    main()
