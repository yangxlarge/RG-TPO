#!/usr/bin/env python3
"""Independent open-weight Reward Model evaluator (`Skywork-Reward-V2-Qwen3-8B`).

Zero API cost, ~30 seconds for 805 prompts on 1×140GB GPU, used to plot dense
checkpoint-by-checkpoint training & long-horizon anti-collapse trajectories
(paired Win Rate, Delta RM, length, repetition rate, and paired t-test vs Base).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def paired_t_stat(diffs: List[float]) -> float:
    n = len(diffs)
    if n < 2:
        return 0.0
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(max(var, 1e-12) / n)
    return mean / se


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Skywork-Reward-V2 independent RM evaluator")
    p.add_argument("--rm_model_path", type=str, required=True)
    p.add_argument("--generations_jsonl", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--base_scores_jsonl", type=str, default="", help="Optional base scores for paired WR & t-test")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=4096)
    args = p.parse_args()

    rows = [json.loads(line) for line in Path(args.generations_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.rm_model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.rm_model_path,
        dtype=torch.bfloat16,
        num_labels=1,
    ).to(device)
    model.eval()

    texts = []
    for r in rows:
        conv = list(r["messages"]) + [{"role": "assistant", "content": r["response"]}]
        if getattr(tokenizer, "chat_template", None):
            t = tokenizer.apply_chat_template(conv, tokenize=False)
        else:
            t = "\n\n".join(f"{m['role']}: {m['content']}" for m in conv)
        texts.append(t)

    scores: List[float] = []
    for start in range(0, len(texts), args.batch_size):
        batch_txt = texts[start : start + args.batch_size]
        enc = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        ).to(device)
        out = model(**enc)
        vals = out.logits.squeeze(-1).float().cpu().tolist()
        if isinstance(vals, float):
            vals = [vals]
        scores.extend(vals)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "rm_scores.jsonl"
    with scores_path.open("w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "rm_score": float(s),
                        "num_tokens": int(r.get("num_tokens", 0)),
                        "rep3_rate": float(r.get("rep3_rate", 0.0)),
                        "hit_max_tokens": bool(r.get("hit_max_tokens", False)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    toks = sorted(int(r.get("num_tokens", 0)) for r in rows)
    p95_toks = toks[int(0.95 * (len(toks) - 1))] if toks else 0
    avg_rep3 = sum(float(r.get("rep3_rate", 0.0)) for r in rows) / max(1, len(rows))
    hit_max_pct = 100.0 * sum(1 for r in rows if r.get("hit_max_tokens")) / max(1, len(rows))

    summary: Dict[str, object] = {
        "rm_model_path": args.rm_model_path,
        "generations_jsonl": args.generations_jsonl,
        "num_prompts": len(scores),
        "mean_rm_score": round(sum(scores) / max(1, len(scores)), 5),
        "avg_tokens": round(sum(toks) / max(1, len(toks)), 1),
        "p95_tokens": int(p95_toks),
        "avg_rep3_rate": round(avg_rep3, 5),
        "hit_max_tokens_pct": round(hit_max_pct, 2),
    }

    if args.base_scores_jsonl and Path(args.base_scores_jsonl).exists():
        base_map = {}
        for line in Path(args.base_scores_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            base_map[item["id"]] = float(item["rm_score"])
        diffs = [s - base_map[r["id"]] for r, s in zip(rows, scores) if r["id"] in base_map]
        wins = sum(1 for d in diffs if d > 0)
        ties = sum(1 for d in diffs if d == 0)
        summary["paired_n"] = len(diffs)
        summary["delta_vs_base"] = round(sum(diffs) / max(1, len(diffs)), 5)
        summary["win_rate_vs_base_pct"] = round(100.0 * (wins + 0.5 * ties) / max(1, len(diffs)), 2)
        summary["paired_t_stat"] = round(paired_t_stat(diffs), 3)
    else:
        summary["delta_vs_base"] = 0.0
        summary["win_rate_vs_base_pct"] = 50.0
        summary["paired_t_stat"] = 0.0

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
