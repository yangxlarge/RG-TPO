#!/usr/bin/env python3
"""Unified deterministic vLLM generator for AlpacaEval 2, Arena-Hard v2, and Val-500.

Generates apples-to-apples completions across all checkpoints using identical
chat templates, decoding parameters, explicit EOS/EOT stop tokens, and per-prompt seeds.
Also computes per-completion repetition diagnostics (`rep3_rate`, `hit_max_tokens`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        out = []
        for i, item in enumerate(data):
            if "messages" in item:
                msgs = item["messages"]
            else:
                q = item.get("instruction") or item.get("prompt") or item.get("question")
                msgs = [{"role": "user", "content": str(q)}]
            out.append({"id": item.get("id", item.get("uid", f"q-{i:05d}")), "messages": msgs, "meta": item})
        return out

    out = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "messages" in item:
                msgs = item["messages"]
            elif "turns" in item and isinstance(item["turns"], list):
                first = item["turns"][0]
                q = first["content"] if isinstance(first, dict) else str(first)
                msgs = [{"role": "user", "content": q}]
            else:
                q = item.get("instruction") or item.get("prompt") or item.get("question")
                msgs = [{"role": "user", "content": str(q)}]
            out.append({"id": item.get("pair_id", item.get("uid", item.get("id", f"q-{i:05d}"))), "messages": msgs, "meta": item})
    return out


def compute_ngram_rep_rate(token_ids: List[int], n: int = 3) -> float:
    if len(token_ids) < n + 4:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return round(1.0 - (len(set(ngrams)) / max(1, len(ngrams))), 5)


def collect_stop_token_ids(tokenizer) -> List[int]:
    ids: List[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            ids.append(tokenizer.eos_token_id)
        else:
            ids.extend(int(x) for x in tokenizer.eos_token_id)
    for tok in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    return ids


def main() -> None:
    p = argparse.ArgumentParser(description="Deterministic vLLM completion generator")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--prompts_file", type=str, required=True)
    p.add_argument("--output_jsonl", type=str, required=True)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = deterministic greedy decoding")
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    p.add_argument("--max_model_len", type=int, default=4096)
    args = p.parse_args()

    prompts_data = load_prompts(Path(args.prompts_file))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    stop_token_ids = collect_stop_token_ids(tokenizer)

    formatted = []
    for item in prompts_data:
        if getattr(tokenizer, "chat_template", None):
            txt = tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
        else:
            txt = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in item["messages"]) + "\n\nAssistant: "
        formatted.append(txt)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        seed=args.seed,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        stop_token_ids=stop_token_ids or None,
    )

    outputs = llm.generate(formatted, sampling)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lengths: List[int] = []
    rep3s: List[float] = []
    hit_max = 0
    with out_path.open("w", encoding="utf-8") as f:
        for item, req_out in zip(prompts_data, outputs):
            out0 = req_out.outputs[0]
            text = out0.text.strip()
            tids = list(out0.token_ids)
            n_toks = len(tids)
            rep3 = compute_ngram_rep_rate(tids, n=3)
            truncated = (out0.finish_reason == "length") or (n_toks >= args.max_tokens)
            lengths.append(n_toks)
            rep3s.append(rep3)
            if truncated:
                hit_max += 1
            rec = {
                "id": item["id"],
                "messages": item["messages"],
                "response": text,
                "num_chars": len(text),
                "num_tokens": n_toks,
                "rep3_rate": rep3,
                "hit_max_tokens": bool(truncated),
                "finish_reason": out0.finish_reason,
                "model": args.model_path,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    avg_len = sum(lengths) / max(1, len(lengths))
    avg_rep3 = sum(rep3s) / max(1, len(rep3s))
    hit_pct = 100.0 * hit_max / max(1, len(lengths))
    print(
        f"[vLLM Gen] Wrote {len(outputs)} completions -> {out_path} "
        f"(avg_tokens={avg_len:.1f}, rep3={avg_rep3:.4f}, hit_max={hit_pct:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
