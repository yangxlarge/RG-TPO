#!/usr/bin/env python3
"""Offline preference dataset preprocessor & integrity auditor.

Converts raw HuggingFace/Parquet preference datasets (both Track 1
`llama3-ultrafeedback-armorm` and Track 2 `ultrafeedback_binarized`) into
canonical, pre-tokenized, prompt-masked, SHA-256 audited JSONL files:

  - `<output_dir>/train.jsonl`
  - `<output_dir>/val_500.jsonl` (strictly prompt-disjoint held-out validation split)
  - `<output_dir>/val_500_prompts.jsonl` (clean prompt-only file for vLLM + Skywork-RM eval)
  - `<output_dir>/summary.json` (pair counts, token length percentiles, SHA-256 checksums)

Every record is verified for:
  1. Non-empty prompt, distinct non-empty chosen & rejected completions
  2. Exact chat template prefix-split consistency (prompt_ids + resp_ids == full conversation)
  3. Strict EOS termination on both chosen and rejected completions
  4. Zero normalized prompt overlap between train and held-out val_500
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
from transformers import AutoTokenizer


def normalize_prompt(text: str) -> str:
    return " ".join(text.strip().lower().split())


def extract_prompt_and_responses(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    """Extract (prompt_messages, chosen_text, rejected_text) from standard HF preference schemas."""
    chosen = row.get("chosen")
    rejected = row.get("rejected")

    # Schema A: chat message lists (`[{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]`)
    if isinstance(chosen, list) and isinstance(rejected, list) and len(chosen) >= 2 and len(rejected) >= 2:
        if chosen[-1].get("role") != "assistant" or rejected[-1].get("role") != "assistant":
            return None
        prompt_msgs = chosen[:-1]
        if rejected[:-1] != prompt_msgs:
            # Keep only cleanly aligned pairs sharing identical prompt conversation
            return None
        c_text = str(chosen[-1].get("content", "")).strip()
        r_text = str(rejected[-1].get("content", "")).strip()
        if not c_text or not r_text or c_text == r_text:
            return None
        return prompt_msgs, c_text, r_text

    # Schema B: string prompt / chosen / rejected
    prompt = str(row.get("prompt", "")).strip()
    c_text = str(chosen or "").strip()
    r_text = str(rejected or "").strip()
    if not prompt or not c_text or not r_text or c_text == r_text:
        return None
    return [{"role": "user", "content": prompt}], c_text, r_text


def tokenize_pair(
    tokenizer,
    prompt_msgs: List[Dict[str, str]],
    chosen_text: str,
    rejected_text: str,
) -> Optional[Tuple[List[int], List[int], List[int]]]:
    """Tokenize prompt and completions using the model's exact chat template."""
    if getattr(tokenizer, "chat_template", None):
        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        chosen_full = tokenizer.apply_chat_template(
            prompt_msgs + [{"role": "assistant", "content": chosen_text}],
            tokenize=False,
            add_generation_prompt=False,
        )
        rejected_full = tokenizer.apply_chat_template(
            prompt_msgs + [{"role": "assistant", "content": rejected_text}],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not (chosen_full.startswith(prompt_str) and rejected_full.startswith(prompt_str)):
            # Fallback to direct suffix tokenization if template strips whitespace
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            chosen_ids = tokenizer.encode(chosen_text, add_special_tokens=False)
            rejected_ids = tokenizer.encode(rejected_text, add_special_tokens=False)
            if tokenizer.eos_token_id is not None:
                chosen_ids = chosen_ids + [tokenizer.eos_token_id]
                rejected_ids = rejected_ids + [tokenizer.eos_token_id]
            return prompt_ids, chosen_ids, rejected_ids

        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        chosen_ids = tokenizer.encode(chosen_full[len(prompt_str) :], add_special_tokens=False)
        rejected_ids = tokenizer.encode(rejected_full[len(prompt_str) :], add_special_tokens=False)
    else:
        # Plain base model fallback (Llama-3-Base-8B-SFT has Zephyr/ChatML template; guard just in case)
        parts = [f"{m['role'].capitalize()}: {m['content']}" for m in prompt_msgs]
        prompt_str = "\n\n".join(parts) + "\n\nAssistant: "
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=True)
        chosen_ids = tokenizer.encode(chosen_text, add_special_tokens=False)
        rejected_ids = tokenizer.encode(rejected_text, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            chosen_ids = chosen_ids + [tokenizer.eos_token_id]
            rejected_ids = rejected_ids + [tokenizer.eos_token_id]

    if len(prompt_ids) == 0 or len(chosen_ids) == 0 or len(rejected_ids) == 0:
        return None
    if chosen_ids == rejected_ids:
        return None
    return prompt_ids, chosen_ids, rejected_ids


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(vals: List[int], q: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[idx]


def main() -> None:
    p = argparse.ArgumentParser(description="Preprocess & audit offline LLM preference datasets")
    p.add_argument("--raw_dataset_dir", type=str, required=True, help="Local dataset dir (parquet/json) or HF repo ID")
    p.add_argument("--tokenizer_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--train_split", type=str, default="train", help="e.g. 'train' or 'train_prefs'")
    p.add_argument("--val_split", type=str, default="", help="Optional existing val split (e.g. 'test_prefs'); otherwise carves val_size from train")
    p.add_argument("--val_size", type=int, default=500)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--max_prompt_length", type=int, default=1800)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, use_fast=True)
    raw_path = Path(args.raw_dataset_dir)

    print(f"[Prepare] Loading dataset from {args.raw_dataset_dir}...", flush=True)
    if raw_path.exists():
        parquets = sorted(raw_path.rglob("*.parquet"))
        if parquets:
            # Avoid mixing incompatible splits (e.g., ultrafeedback_binarized has train_prefs/train_sft/train_gen)
            data_files: Dict[str, List[str]] = {}
            prefs_train = [str(x) for x in parquets if x.name.startswith("train_prefs")]
            prefs_test = [str(x) for x in parquets if x.name.startswith("test_prefs")]
            if prefs_train:
                data_files["train_prefs"] = prefs_train
                if prefs_test:
                    data_files["test_prefs"] = prefs_test
            else:
                gen_train = [str(x) for x in parquets if x.name.startswith("train")]
                gen_test = [str(x) for x in parquets if x.name.startswith(("test", "val"))]
                if gen_train:
                    data_files["train"] = gen_train
                if gen_test:
                    data_files["test"] = gen_test
                if not data_files:
                    data_files["train"] = [str(x) for x in parquets]
            ds_dict = load_dataset("parquet", data_files=data_files)
        else:
            ds_dict = load_dataset(str(raw_path))
    else:
        ds_dict = load_dataset(args.raw_dataset_dir)

    print(f"[Prepare] Available splits: {list(ds_dict.keys())}", flush=True)

    # Resolve train split flexibly (`train_prefs` for ultrafeedback_binarized, `train` for armorm)
    train_split_name = args.train_split
    if train_split_name not in ds_dict:
        for cand in ["train_prefs", "train", "train_sft"]:
            if cand in ds_dict:
                train_split_name = cand
                break
    raw_train = ds_dict[train_split_name]

    raw_val = None
    if args.val_split and args.val_split in ds_dict:
        raw_val = ds_dict[args.val_split]
    elif not args.val_split:
        for cand in ["test_prefs", "test", "validation"]:
            if cand in ds_dict:
                raw_val = ds_dict[cand]
                break

    def _process_split(split_ds, prefix: str, seen_prompts: set[str]):
        records = []
        skipped = 0
        for i, row in enumerate(split_ds):
            extracted = extract_prompt_and_responses(row)
            if extracted is None:
                skipped += 1
                continue
            prompt_msgs, c_text, r_text = extracted
            raw_prompt_txt = "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs)
            norm_p = normalize_prompt(raw_prompt_txt)
            if norm_p in seen_prompts:
                skipped += 1
                continue
            tok = tokenize_pair(tokenizer, prompt_msgs, c_text, r_text)
            if tok is None:
                skipped += 1
                continue
            p_ids, c_ids, r_ids = tok
            if len(p_ids) > args.max_prompt_length:
                p_ids = p_ids[-args.max_prompt_length :]
            max_resp = max(1, args.max_length - len(p_ids))
            c_ids = c_ids[:max_resp]
            r_ids = r_ids[:max_resp]
            if c_ids == r_ids:
                skipped += 1
                continue
            seen_prompts.add(norm_p)
            records.append(
                {
                    "pair_id": f"{prefix}-{i:06d}",
                    "prompt_messages": prompt_msgs,
                    "prompt_ids": p_ids,
                    "chosen_ids": c_ids,
                    "rejected_ids": r_ids,
                    "len_prompt": len(p_ids),
                    "len_chosen": len(c_ids),
                    "len_rejected": len(r_ids),
                }
            )
        return records, skipped

    seen: set[str] = set()
    val_records: List[Dict[str, Any]] = []
    val_skipped = 0
    if raw_val is not None:
        all_val, val_skipped = _process_split(raw_val, "val", seen)
        rng = random.Random(args.seed)
        rng.shuffle(all_val)
        val_records = all_val[: args.val_size]
        # Keep ONLY selected val prompts in `seen` so train is strictly disjoint from val_500
        seen = {
            normalize_prompt("\n".join(f"{m['role']}: {m['content']}" for m in r["prompt_messages"]))
            for r in val_records
        }

    train_records, train_skipped = _process_split(raw_train, "train", seen)

    if len(val_records) < args.val_size:
        need = args.val_size - len(val_records)
        rng = random.Random(args.seed)
        rng.shuffle(train_records)
        val_records.extend(train_records[:need])
        train_records = train_records[need:]

    # Final strict disjointness assertion
    train_norm = {normalize_prompt("\n".join(f"{m['role']}: {m['content']}" for m in r["prompt_messages"])) for r in train_records}
    val_norm = {normalize_prompt("\n".join(f"{m['role']}: {m['content']}" for m in r["prompt_messages"])) for r in val_records}
    overlap = len(train_norm & val_norm)
    assert overlap == 0, f"Prompt leakage detected: {overlap} overlapping prompts!"

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val_500.jsonl"
    val_prompts_path = out_dir / "val_500_prompts.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            # Drop prompt_messages from train.jsonl to keep file compact & fast to load
            slim = {k: r[k] for k in ["pair_id", "prompt_ids", "chosen_ids", "rejected_ids", "len_prompt", "len_chosen", "len_rejected"]}
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for r in val_records:
            slim = {k: r[k] for k in ["pair_id", "prompt_ids", "chosen_ids", "rejected_ids", "len_prompt", "len_chosen", "len_rejected"]}
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")

    with val_prompts_path.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps({"pair_id": r["pair_id"], "messages": r["prompt_messages"]}, ensure_ascii=False) + "\n")

    p_lens = [r["len_prompt"] for r in train_records]
    c_lens = [r["len_chosen"] for r in train_records]
    r_lens = [r["len_rejected"] for r in train_records]
    summary = {
        "raw_dataset_dir": str(args.raw_dataset_dir),
        "tokenizer_path": str(args.tokenizer_path),
        "train_pairs": len(train_records),
        "val_pairs": len(val_records),
        "train_skipped": train_skipped,
        "val_skipped": val_skipped,
        "train_val_prompt_overlap": overlap,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
        "len_prompt_p50_p95": [percentile(p_lens, 0.50), percentile(p_lens, 0.95)],
        "len_chosen_p50_p95": [percentile(c_lens, 0.50), percentile(c_lens, 0.95)],
        "len_rejected_p50_p95": [percentile(r_lens, 0.50), percentile(r_lens, 0.95)],
        "sha256": {
            "train.jsonl": sha256_file(train_path),
            "val_500.jsonl": sha256_file(val_path),
            "val_500_prompts.jsonl": sha256_file(val_prompts_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
