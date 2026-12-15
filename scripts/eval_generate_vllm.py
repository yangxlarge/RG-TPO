#!/usr/bin/env python3
"""Unified deterministic vLLM generator for AlpacaEval 2, Arena-Hard v2, and Val-500.

Generates apples-to-apples completions across all checkpoints using identical
chat templates, decoding parameters, and per-prompt seeds.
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
    )

    outputs = llm.generate(formatted, sampling)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lengths = []
    with out_path.open("w", encoding="utf-8") as f:
        for item, req_out in zip(prompts_data, outputs):
            text = req_out.outputs[0].text.strip()
            n_toks = len(req_out.outputs[0].token_ids)
            lengths.append(n_toks)
            rec = {
                "id": item["id"],
                "messages": item["messages"],
                "response": text,
                "num_chars": len(text),
                "num_tokens": n_toks,
                "model": args.model_path,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    avg_len = sum(lengths) / max(1, len(lengths))
    print(f"[vLLM Gen] Wrote {len(outputs)} completions -> {out_path} (avg_tokens={avg_len:.1f})", flush=True)


if __name__ == "__main__":
    main()
