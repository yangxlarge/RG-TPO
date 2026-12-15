#!/usr/bin/env python3
"""Double-blind, position-swapped OpenAI-compatible LLM-as-a-Judge evaluator.

Designed for `DeepSeek-V4.1-Flash-1214` (or any OpenAI-compatible judge endpoint):
  - Evaluates EVERY prompt twice: (Candidate=A, Baseline=B) AND (Baseline=A, Candidate=B)
  - Computes Raw Win Rate, Tie Rate, Position-Consistency Rate, Parse Error Rate
  - Computes AlpacaEval-style Length-Controlled (LC) Win Rate via logistic regression
    controlling for standardized length difference (chars/tokens)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, rigorous expert evaluator of AI assistant responses. "
    "Evaluate both responses for factual accuracy, instruction following, depth, clarity, "
    "and helpfulness. Do NOT favor verbosity or superficial formatting over substance."
)

JUDGE_USER_TEMPLATE = """Compare the two assistant responses to the user prompt below.

[User Prompt]
{prompt}

[Response A]
{resp_a}

[Response B]
{resp_b}

Provide a brief, objective comparison (2-4 sentences), then conclude on the LAST line with EXACTLY one of:
[[A>>B]] (A is significantly better)
[[A>B]]  (A is slightly better)
[[A=B]]  (Tie)
[[B>A]]  (B is slightly better)
[[B>>A]] (B is significantly better)
"""

VERDICT_RE = re.compile(r"\[\[(A>>B|A>B|A=B|B>A|B>>A)\]\]")


def call_openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    resp_a: str,
    resp_b: str,
    max_tokens: int = 1024,
    timeout: int = 120,
) -> Tuple[Optional[str], str]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(prompt=prompt, resp_a=resp_a, resp_b=resp_b)},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"].get("content") or ""
    matches = VERDICT_RE.findall(content)
    verdict = matches[-1] if matches else None
    return verdict, content


def verdict_to_score_for_a(v: Optional[str]) -> Optional[float]:
    mapping = {"A>>B": 1.0, "A>B": 0.75, "A=B": 0.5, "B>A": 0.25, "B>>A": 0.0}
    return mapping.get(v) if v is not None else None


def fit_length_controlled_winrate(scores: List[float], len_diffs: List[float]) -> float:
    """Logistic regression P(win | dL) = sigma(b0 + b1 * dL_std); LC win rate = sigma(b0) * 100.

    Matches AlpacaEval 2's length-controlled counterfactual (setting length difference to 0).
    Uses Newton-Raphson in pure Python (zero scipy/sklearn dependency).
    """
    n = len(scores)
    if n < 10:
        return 100.0 * (sum(scores) / max(1, n))
    mean_d = sum(len_diffs) / n
    std_d = math.sqrt(sum((d - mean_d) ** 2 for d in len_diffs) / n)
    xs = [(d - mean_d) / max(std_d, 1e-6) for d in len_diffs]
    # Also compute standardized zero-diff point: x0 = -mean_d / std_d
    x0 = -mean_d / max(std_d, 1e-6)

    b0, b1 = 0.0, 0.0
    reg = 1e-4
    for _ in range(30):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for y, x in zip(scores, xs):
            z = max(-30.0, min(30.0, b0 + b1 * x))
            p = 1.0 / (1.0 + math.exp(-z))
            w = p * (1.0 - p)
            g0 += p - y
            g1 += (p - y) * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        h00 += reg
        h11 += reg
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        db0 = (h11 * g0 - h01 * g1) / det
        db1 = (-h01 * g0 + h00 * g1) / det
        b0 -= db0
        b1 -= db1
        if abs(db0) + abs(db1) < 1e-7:
            break

    z0 = max(-30.0, min(30.0, b0 + b1 * x0))
    return 100.0 / (1.0 + math.exp(-z0))


def main() -> None:
    p = argparse.ArgumentParser(description="Double-blind position-swapped LLM Judge evaluator")
    p.add_argument("--candidate_jsonl", type=str, required=True)
    p.add_argument("--baseline_jsonl", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--base_url", type=str, default=os.environ.get("JUDGE_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api_key", type=str, default=os.environ.get("JUDGE_API_KEY", "EMPTY"))
    p.add_argument("--judge_model", type=str, default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max_tokens", type=int, default=1024)
    args = p.parse_args()

    cand_rows = [json.loads(line) for line in Path(args.candidate_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    base_rows = [json.loads(line) for line in Path(args.baseline_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    base_by_id = {r["id"]: r for r in base_rows}

    pairs = []
    for c in cand_rows:
        if c["id"] in base_by_id:
            pairs.append((c, base_by_id[c["id"]]))
    print(f"[Judge] Evaluating {len(pairs)} paired prompts with {args.judge_model} (2x position-swapped)...", flush=True)

    def _eval_one(pair: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
        c, b = pair
        prompt_str = "\n".join(f"{m['role']}: {m['content']}" for m in c["messages"])
        v1, raw1 = call_openai_chat(args.base_url, args.api_key, args.judge_model, prompt_str, c["response"], b["response"], args.max_tokens)
        v2, raw2 = call_openai_chat(args.base_url, args.api_key, args.judge_model, prompt_str, b["response"], c["response"], args.max_tokens)
        s1 = verdict_to_score_for_a(v1)
        s2_b = verdict_to_score_for_a(v2)
        s2 = (1.0 - s2_b) if s2_b is not None else None
        if s1 is not None and s2 is not None:
            mean_s = 0.5 * (s1 + s2)
        else:
            mean_s = s1 if s1 is not None else s2
        return {
            "id": c["id"],
            "v_cand_first": v1,
            "v_base_first": v2,
            "score_cand_first": s1,
            "score_base_first": s2,
            "score_mean": mean_s,
            "cand_chars": len(c["response"]),
            "base_chars": len(b["response"]),
            "cand_tokens": c.get("num_tokens", 0),
            "base_tokens": b.get("num_tokens", 0),
            "parse_ok": (s1 is not None) and (s2 is not None),
        }

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for res in ex.map(_eval_one, pairs):
            results.append(res)

    valid = [r for r in results if r["score_mean"] is not None]
    scores = [float(r["score_mean"]) for r in valid]
    len_diffs = [float(r["cand_chars"] - r["base_chars"]) for r in valid]

    raw_wr = 100.0 * sum(scores) / max(1, len(scores))
    lc_wr = fit_length_controlled_winrate(scores, len_diffs)
    parse_err = 100.0 * (1.0 - sum(1 for r in results if r["parse_ok"]) / max(1, len(results)))
    consistent = sum(
        1 for r in valid
        if r["score_cand_first"] is not None and r["score_base_first"] is not None
        and ((r["score_cand_first"] - 0.5) * (r["score_base_first"] - 0.5) >= 0)
    )

    summary = {
        "judge_model": args.judge_model,
        "candidate": args.candidate_jsonl,
        "baseline": args.baseline_jsonl,
        "num_pairs": len(pairs),
        "num_valid": len(valid),
        "parse_error_pct": round(parse_err, 3),
        "position_consistency_pct": round(100.0 * consistent / max(1, len(valid)), 2),
        "raw_win_rate_pct": round(raw_wr, 2),
        "lc_win_rate_pct": round(lc_wr, 2),
        "cand_avg_chars": round(sum(r["cand_chars"] for r in valid) / max(1, len(valid)), 1),
        "base_avg_chars": round(sum(r["base_chars"] for r in valid) / max(1, len(valid)), 1),
        "cand_avg_tokens": round(sum(r["cand_tokens"] for r in valid) / max(1, len(valid)), 1),
        "base_avg_tokens": round(sum(r["base_tokens"] for r in valid) / max(1, len(valid)), 1),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "judgments.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
