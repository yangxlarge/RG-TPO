#!/usr/bin/env python3
"""Single-GPU automated checkpoint evaluator & watcher for real generation curves.

Runs strictly isolated subprocesses (vLLM generation -> Skywork-Reward-V2-Qwen3-8B)
so GPU memory returns to 0 MiB between checkpoints.

Outputs:
  - Base benchmark cache: eval_results/base_<track>/alpaca_eval_2/{generations.jsonl,rm_scores.jsonl,summary.json}
  - Per-checkpoint eval:  eval_results/<run_name>/<ckpt_name>/alpaca_eval_2/...
  - Monitor curve feed:   outputs/<run_name>/eval_curve.jsonl  (auto-plotted by build_monitor_html.py)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_DIR = Path(__file__).resolve().parents[1]


def _extract_step(ckpt_dir: Path) -> Optional[int]:
    meta_p = ckpt_dir / "train_meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if "global_step" in meta:
                return int(meta["global_step"])
        except Exception:
            pass
    name = ckpt_dir.name
    if "step-" in name:
        digits = "".join(c for c in name.split("step-")[-1] if c.isdigit())
        if digits:
            return int(digits)
    return None


def _is_ckpt_complete(ckpt_dir: Path) -> bool:
    if not ckpt_dir.is_dir():
        return False
    # train_meta.json is written LAST in save_checkpoint() after safetensors & tokenizer
    return (ckpt_dir / "train_meta.json").is_file() and (ckpt_dir / "config.json").is_file()


def _infer_track(run_dir: Path) -> Tuple[str, str, int]:
    cfg_p = run_dir / "run_config.json"
    cfg: Dict[str, Any] = {}
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    mp = str(cfg.get("model_name_or_path", "")).lower()
    if "sft" in mp or "track2" in run_dir.name.lower() or "t2_" in run_dir.name.lower():
        return "track2", str(REPO_DIR / "models" / "llama3_8b_sft"), 473
    return "track1", str(REPO_DIR / "models" / "llama3_8b_instruct"), 467


def _pick_idle_gpu(min_free_gb: float = 90.0) -> Optional[str]:
    """Return GPU index with maximum free memory (>= min_free_gb and util <= 10%), else None."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    best_idx: Optional[str] = None
    best_free = -1.0
    for ln in out.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 3:
            continue
        idx, free_mib, util = parts[0], float(parts[1]), float(parts[2])
        free_gb = free_mib / 1024.0
        if free_gb >= min_free_gb and util <= 10.0 and free_gb > best_free:
            best_free = free_gb
            best_idx = idx
    return best_idx


def _resolve_env(args: argparse.Namespace) -> Optional[Dict[str, str]]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if args.gpu == "auto":
        gid = _pick_idle_gpu(min_free_gb=args.min_free_gb)
        if gid is None:
            print(
                f"[EvalWatch] No idle GPU with >= {args.min_free_gb:.0f} GiB free right now; waiting...",
                flush=True,
            )
            return None
        env["CUDA_VISIBLE_DEVICES"] = gid
    elif args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    return env


def _run_cmd(cmd: List[str], env: Dict[str, str]) -> None:
    print(f"[EvalWatch | GPU={env.get('CUDA_VISIBLE_DEVICES', 'default')}] $", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def ensure_base_eval(
    *,
    track: str,
    base_model_path: str,
    prompts_file: Path,
    rm_model_path: Path,
    eval_root: Path,
    python_bin: str,
    gpu_mem_util: float,
    env: Dict[str, str],
) -> Tuple[Path, Dict[str, Any]]:
    base_dir = eval_root / f"base_{track}" / "alpaca_eval_2"
    gen_jsonl = base_dir / "generations.jsonl"
    rm_scores = base_dir / "rm_scores.jsonl"
    summary_p = base_dir / "summary.json"

    if not gen_jsonl.is_file():
        print(f"[EvalWatch] Generating 0-step Base ({track}) completions on {prompts_file.name}...", flush=True)
        _run_cmd(
            [
                python_bin,
                str(REPO_DIR / "scripts" / "eval_generate_vllm.py"),
                "--model_path",
                base_model_path,
                "--prompts_file",
                str(prompts_file),
                "--output_jsonl",
                str(gen_jsonl),
                "--temperature",
                "0.0",
                "--max_tokens",
                "2048",
                "--gpu_memory_utilization",
                str(gpu_mem_util),
                "--seed",
                "42",
            ],
            env,
        )

    if not rm_scores.is_file() or not summary_p.is_file():
        print(f"[EvalWatch] Scoring 0-step Base ({track}) with Skywork-Reward-V2...", flush=True)
        _run_cmd(
            [
                python_bin,
                str(REPO_DIR / "scripts" / "eval_skywork_rm.py"),
                "--rm_model_path",
                str(rm_model_path),
                "--generations_jsonl",
                str(gen_jsonl),
                "--output_dir",
                str(base_dir),
                "--batch_size",
                "16",
            ],
            env,
        )

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    return rm_scores, summary


def _load_evaluated_ckpts(curve_path: Path) -> set[str]:
    done: set[str] = set()
    if not curve_path.is_file():
        return done
    for ln in curve_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            if "checkpoint" in rec:
                done.add(str(rec["checkpoint"]))
        except Exception:
            continue
    return done


def _append_curve(curve_path: Path, record: Dict[str, Any]) -> None:
    with curve_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def evaluate_once(args: argparse.Namespace) -> int:
    outputs_dir = Path(args.outputs_dir)
    eval_root = Path(args.eval_root)
    prompts_file = Path(args.prompts_file)
    rm_model_path = Path(args.rm_model_path)

    # Always make sure Track 1 Base is evaluated first if requested
    if args.ensure_base_track1:
        base_summary_p = eval_root / "base_track1" / "alpaca_eval_2" / "summary.json"
        if not base_summary_p.is_file():
            env = _resolve_env(args)
            if env is None:
                return 0
            ensure_base_eval(
                track="track1",
                base_model_path=str(REPO_DIR / "models" / "llama3_8b_instruct"),
                prompts_file=prompts_file,
                rm_model_path=rm_model_path,
                eval_root=eval_root,
                python_bin=args.python_bin,
                gpu_mem_util=args.gpu_memory_utilization,
                env=env,
            )

    evaluated_count = 0
    if not outputs_dir.is_dir():
        return 0

    for run_dir in sorted(outputs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        if args.run_filter and args.run_filter not in run_dir.name:
            continue

        track, base_model_path, steps_per_epoch = _infer_track(run_dir)
        ckpts = [
            c
            for c in sorted(run_dir.iterdir())
            if c.is_dir()
            and (c.name.startswith("checkpoint-") or c.name == "final")
            and _is_ckpt_complete(c)
        ]
        ckpts.sort(key=lambda c: (_extract_step(c) or 0, c.name))
        if not ckpts:
            continue

        curve_path = run_dir / "eval_curve.jsonl"
        done_ckpts = _load_evaluated_ckpts(curve_path)
        pending = [c for c in ckpts if c.name not in done_ckpts]
        if not pending and "base-step-0" in done_ckpts:
            continue

        base_summary_p = eval_root / f"base_{track}" / "alpaca_eval_2" / "summary.json"
        if base_summary_p.is_file():
            base_scores_jsonl = eval_root / f"base_{track}" / "alpaca_eval_2" / "rm_scores.jsonl"
            base_summary = json.loads(base_summary_p.read_text(encoding="utf-8"))
        else:
            env = _resolve_env(args)
            if env is None:
                return evaluated_count
            base_scores_jsonl, base_summary = ensure_base_eval(
                track=track,
                base_model_path=base_model_path,
                prompts_file=prompts_file,
                rm_model_path=rm_model_path,
                eval_root=eval_root,
                python_bin=args.python_bin,
                gpu_mem_util=args.gpu_memory_utilization,
                env=env,
            )

        # Ensure Step-0 Base anchor row is present in eval_curve.jsonl
        if "base-step-0" not in done_ckpts:
            _append_curve(
                curve_path,
                {
                    "step": 0,
                    "epoch": 0.0,
                    "checkpoint": "base-step-0",
                    "benchmark": "alpaca_eval_2",
                    "eval/mean_rm_score": float(base_summary["mean_rm_score"]),
                    "eval/win_rate_vs_base_pct": 50.0,
                    "eval/delta_vs_base": 0.0,
                    "eval/paired_t_stat": 0.0,
                    "eval/avg_tokens": float(base_summary["avg_tokens"]),
                    "eval/p95_tokens": int(base_summary.get("p95_tokens", 0)),
                    "eval/avg_rep3_rate": float(base_summary.get("avg_rep3_rate", 0.0)),
                    "eval/hit_max_tokens_pct": float(base_summary.get("hit_max_tokens_pct", 0.0)),
                    "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
            )
            done_ckpts.add("base-step-0")

        for ckpt_dir in pending:
            step = _extract_step(ckpt_dir)
            if step is None:
                continue

            env = _resolve_env(args)
            if env is None:
                return evaluated_count

            out_dir = eval_root / run_dir.name / ckpt_dir.name / "alpaca_eval_2"
            gen_jsonl = out_dir / "generations.jsonl"
            summary_p = out_dir / "summary.json"

            print(f"[EvalWatch] Evaluating {run_dir.name} / {ckpt_dir.name} (step={step})...", flush=True)
            t0 = time.time()
            if not gen_jsonl.is_file():
                _run_cmd(
                    [
                        args.python_bin,
                        str(REPO_DIR / "scripts" / "eval_generate_vllm.py"),
                        "--model_path",
                        str(ckpt_dir),
                        "--prompts_file",
                        str(prompts_file),
                        "--output_jsonl",
                        str(gen_jsonl),
                        "--temperature",
                        "0.0",
                        "--max_tokens",
                        "2048",
                        "--gpu_memory_utilization",
                        str(args.gpu_memory_utilization),
                        "--seed",
                        "42",
                    ],
                    env,
                )

            if not summary_p.is_file():
                _run_cmd(
                    [
                        args.python_bin,
                        str(REPO_DIR / "scripts" / "eval_skywork_rm.py"),
                        "--rm_model_path",
                        str(rm_model_path),
                        "--generations_jsonl",
                        str(gen_jsonl),
                        "--output_dir",
                        str(out_dir),
                        "--base_scores_jsonl",
                        str(base_scores_jsonl),
                        "--batch_size",
                        "16",
                    ],
                    env,
                )

            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            rec = {
                "step": step,
                "epoch": round(step / float(steps_per_epoch), 4),
                "checkpoint": ckpt_dir.name,
                "benchmark": "alpaca_eval_2",
                "eval/mean_rm_score": float(summary["mean_rm_score"]),
                "eval/win_rate_vs_base_pct": float(summary["win_rate_vs_base_pct"]),
                "eval/delta_vs_base": float(summary["delta_vs_base"]),
                "eval/paired_t_stat": float(summary["paired_t_stat"]),
                "eval/avg_tokens": float(summary["avg_tokens"]),
                "eval/p95_tokens": int(summary.get("p95_tokens", 0)),
                "eval/avg_rep3_rate": float(summary.get("avg_rep3_rate", 0.0)),
                "eval/hit_max_tokens_pct": float(summary.get("hit_max_tokens_pct", 0.0)),
                "eval/sec_elapsed": round(time.time() - t0, 1),
                "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            _append_curve(curve_path, rec)
            done_ckpts.add(ckpt_dir.name)
            evaluated_count += 1
            print(
                f"[EvalWatch] DONE {run_dir.name} @ step {step}: "
                f"WR_vs_Base={rec['eval/win_rate_vs_base_pct']:.2f}% | "
                f"RM={rec['eval/mean_rm_score']:.4f} (delta={rec['eval/delta_vs_base']:+.4f}, t={rec['eval/paired_t_stat']:.2f}) | "
                f"len={rec['eval/avg_tokens']:.1f} | rep3={rec['eval/avg_rep3_rate']:.4f} ({rec['eval/sec_elapsed']}s)",
                flush=True,
            )

    return evaluated_count


def main() -> None:
    p = argparse.ArgumentParser(description="Single-GPU auto-evaluator for checkpoints (AlpacaEval 2 + Skywork-RM)")
    p.add_argument("--outputs_dir", type=str, default=str(REPO_DIR / "outputs"))
    p.add_argument("--eval_root", type=str, default=str(REPO_DIR / "eval_results"))
    p.add_argument(
        "--prompts_file",
        type=str,
        default=str(REPO_DIR / "data" / "eval" / "alpaca_eval_2" / "alpaca_eval.json"),
    )
    p.add_argument(
        "--rm_model_path",
        type=str,
        default=str(REPO_DIR / "models" / "skywork_rm_v2_qwen3_8b"),
    )
    p.add_argument("--python_bin", type=str, default=sys.executable)
    p.add_argument("--gpu", type=str, default="auto", help="'auto' picks cleanest idle GPU, or explicit index like '5'")
    p.add_argument("--min_free_gb", type=float, default=90.0, help="Minimum free VRAM (GiB) required in --gpu auto mode")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.35, help="vLLM memory fraction (~49GiB on 140G GPU)")
    p.add_argument("--run_filter", type=str, default="", help="Optional substring filter on run names")
    p.add_argument("--ensure_base_track1", action="store_true", default=True)
    p.add_argument("--watch", action="store_true", help="Continuously poll for newly saved checkpoints")
    p.add_argument("--poll_seconds", type=int, default=60)
    args = p.parse_args()

    if not args.watch:
        n = evaluate_once(args)
        print(f"[EvalWatch] Single pass complete ({n} new checkpoints evaluated).", flush=True)
        return

    print(
        f"[EvalWatch] Watching {args.outputs_dir} (gpu={args.gpu}, min_free={args.min_free_gb:.0f}G, "
        f"vllm_util={args.gpu_memory_utilization}) every {args.poll_seconds}s...",
        flush=True,
    )
    while True:
        try:
            evaluate_once(args)
        except Exception as exc:
            print(f"[EvalWatch] ERROR during sweep: {exc}", file=sys.stderr, flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
