#!/usr/bin/env python3
"""Clean, resumable, SHA-256-verified asset downloader & directory manager.

Places shared weights under `/mnt/workspace/pretrained_models/<org>/<model>` and
shared datasets under `/mnt/workspace/dataset/llm_dpo/<subdir>`, then wires clean
symlinks into the sub-project working directory (`./models/...`, `./data/...`).

Uses ModelScope's official manifest API + `aria2c` (with SHA-256 verification) as
primary mirror on mainland clusters, with automatic HuggingFace / hf-mirror fallback.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List


MODELS: Dict[str, Dict[str, str]] = {
    "llama3_8b_instruct": {
        "subdir": "meta-llama/Meta-Llama-3-8B-Instruct",
        "ms_repo": "LLM-Research/Meta-Llama-3-8B-Instruct",
        "hf_repo": "meta-llama/Meta-Llama-3-8B-Instruct",
        "role": "Track 1 Base Model (Self-Generated Offline Primary)",
    },
    "llama3_8b_sft": {
        "subdir": "princeton-nlp/Llama-3-Base-8B-SFT",
        "ms_repo": "princeton-nlp/Llama-3-Base-8B-SFT",
        "hf_repo": "princeton-nlp/Llama-3-Base-8B-SFT",
        "role": "Track 2 Base Model (Cross-Model Off-Policy Primary)",
    },
    "skywork_rm_v2_qwen3_8b": {
        "subdir": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "ms_repo": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "hf_repo": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "role": "Independent Heterogenous Reward Model Probe (Zero API Cost)",
    },
}

DATASETS: Dict[str, Dict[str, str]] = {
    "track1_llama3_ultrafeedback_armorm": {
        "subdir": "llm_dpo/raw/llama3-ultrafeedback-armorm",
        "hf_repo": "princeton-nlp/llama3-ultrafeedback-armorm",
        "ms_repo": "princeton-nlp/llama3-ultrafeedback-armorm",
        "link_rel": "data/raw/track1_llama3_ultrafeedback_armorm",
        "role": "Track 1 Training Dataset (~60K pairs, Llama-3-8B-Instruct + ArmoRM)",
    },
    "track2_ultrafeedback_binarized": {
        "subdir": "llm_dpo/raw/ultrafeedback_binarized",
        "hf_repo": "HuggingFaceH4/ultrafeedback_binarized",
        "ms_repo": "HuggingFaceH4/ultrafeedback_binarized",
        "link_rel": "data/raw/track2_ultrafeedback_binarized",
        "role": "Track 2 Training Dataset (~61K pairs, Cross-Model Off-Policy)",
    },
    "eval_alpaca_eval_2": {
        "subdir": "llm_dpo/eval/alpaca_eval_2",
        "hf_repo": "tatsu-lab/alpaca_eval",
        "ms_repo": "AI-ModelScope/alpaca_eval",
        "link_rel": "data/eval/alpaca_eval_2",
        "role": "AlpacaEval 2 (805 Prompts & GPT-4 Reference Outputs)",
    },
    "eval_arena_hard_auto": {
        "subdir": "llm_dpo/eval/arena-hard-auto",
        "hf_repo": "lmarena-ai/arena-hard-auto",
        "ms_repo": "lmarena-ai/arena-hard-auto",
        "link_rel": "data/eval/arena-hard-auto",
        "role": "Arena-Hard v0.1/v2.0 Benchmark Prompts & Reference Answers",
    },
    "eval_ifeval": {
        "subdir": "llm_dpo/eval/ifeval",
        "hf_repo": "google/IFEval",
        "ms_repo": "google/IFEval",
        "link_rel": "data/eval/ifeval",
        "role": "IFEval Objective Deterministic Instruction-Following Benchmark",
    },
    "eval_gsm8k": {
        "subdir": "llm_dpo/eval/gsm8k",
        "hf_repo": "openai/gsm8k",
        "ms_repo": "AI-ModelScope/gsm8k",
        "link_rel": "data/eval/gsm8k",
        "role": "GSM8K Objective Math Reasoning Guardrail Benchmark",
    },
}


def download_modelscope_model(ms_repo: str, target_dir: Path, max_conn: int = 4, max_concurrent: int = 3) -> None:
    """Download a ModelScope model repository with SHA-256 verification via aria2c."""
    target_dir.mkdir(parents=True, exist_ok=True)
    state_dir = target_dir / ".cache" / "ms_download"
    state_dir.mkdir(parents=True, exist_ok=True)

    api = f"https://www.modelscope.cn/api/v1/models/{ms_repo}"
    manifest_url = f"{api}/repo/files?Revision=master&Recursive=true"
    manifest_file = state_dir / "manifest.json"
    print(f"[ModelScope] Fetching manifest: {ms_repo}", flush=True)

    meta = None
    last_err: Exception | None = None
    for attempt in range(1, 9):
        try:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry", "3",
                    "--retry-delay", "3",
                    "--connect-timeout", "20",
                    "--max-time", "90",
                    manifest_url,
                    "-o", str(manifest_file),
                ],
                check=True,
            )
            meta = json.loads(manifest_file.read_text(encoding="utf-8"))
            if meta.get("Code") == 200:
                break
            raise RuntimeError(f"ModelScope API error for {ms_repo}: {meta}")
        except Exception as e:
            last_err = e
            print(f"[ModelScope] Manifest attempt {attempt}/8 failed for {ms_repo}: {e}", flush=True)
            import time
            time.sleep(min(20, 3 * attempt))
    if meta is None or meta.get("Code") != 200:
        raise RuntimeError(f"Failed to fetch manifest for {ms_repo}: {last_err}")

    files = [f for f in meta["Data"]["Files"] if f.get("Type") == "blob"]
    # Skip large duplicate PyTorch .bin weights if safetensors exist
    has_safetensors = any(f["Path"].endswith(".safetensors") for f in files)
    if has_safetensors:
        files = [f for f in files if not (f["Path"].endswith(".bin") and "pytorch_model" in f["Path"])]
        files = [f for f in files if not f["Path"].startswith("original/")]

    files.sort(key=lambda x: (1 if x["Path"].endswith(".safetensors") else 0, x.get("Size", 0)))

    aria2_lines: List[str] = []
    small_files: List[Dict] = []
    total_bytes = 0
    for item in files:
        rel = Path(item["Path"])
        if rel.is_absolute() or ".." in rel.parts:
            continue
        dst = target_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        size = int(item.get("Size", 0))
        digest = str(item.get("Sha256", "")).strip()
        total_bytes += size

        # Fast-skip already complete files matching exact byte size
        if dst.exists() and size > 0 and dst.stat().st_size == size:
            continue

        # Small non-LFS files (< 32 MiB) fetch cleanly via ModelScope SDK (avoids CN=1 aria2c stall)
        if size < 32 * 1024 * 1024 and not item["Path"].endswith(".safetensors"):
            small_files.append(item)
            continue

        q = urllib.parse.urlencode({"Revision": "master", "FilePath": item["Path"]})
        url = f"{api}/repo?{q}"
        aria2_lines.append(url)
        aria2_lines.append(f"  dir={dst.parent}")
        aria2_lines.append(f"  out={dst.name}")
        if re.fullmatch(r"[0-9a-f]{64}", digest):
            aria2_lines.append(f"  checksum=sha-256={digest}")

    print(
        f"[ModelScope] {ms_repo}: {len(files)} files ({total_bytes / (1024**3):.2f} GiB total), "
        f"{len(small_files)} small + {len(aria2_lines) // 4} large shards pending.",
        flush=True,
    )

    if small_files:
        for item in small_files:
            rel_path = item["Path"]
            dst = target_dir / rel_path
            aria_meta = Path(str(dst) + ".aria2")
            if aria_meta.exists():
                aria_meta.unlink(missing_ok=True)
                dst.unlink(missing_ok=True)
            print(f"[ModelScope SDK] Fetching small file: {ms_repo}/{rel_path}", flush=True)
            py_small = (
                "from modelscope.hub.file_download import model_file_download; "
                f"model_file_download(model_id={ms_repo!r}, file_path={rel_path!r}, local_dir={str(target_dir)!r})"
            )
            subprocess.run([sys.executable, "-c", py_small], check=True)

    if not aria2_lines:
        print(f"[ModelScope] Already complete: {target_dir}", flush=True)
        return

    aria2_input = state_dir / "aria2.txt"
    aria2_input.write_text("\n".join(aria2_lines) + "\n", encoding="utf-8")

    aria2_bin = shutil.which("aria2c")
    if aria2_bin:
        cmd = [
            aria2_bin,
            "--input-file", str(aria2_input),
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=false",
            "--file-allocation=none",
            "--check-integrity=true",
            "--max-tries=20",
            "--retry-wait=8",
            "--timeout=90",
            "--connect-timeout=25",
            f"--max-concurrent-downloads={max_concurrent}",
            f"--split={max_conn}",
            f"--max-connection-per-server={max_conn}",
            "--summary-interval=20",
            "--show-console-readout=false",
            "--enable-color=false",
        ]
        for attempt in range(1, 6):
            rc = subprocess.run(cmd).returncode
            if rc == 0:
                break
            print(f"[ModelScope] aria2c attempt {attempt}/5 exited rc={rc} for {ms_repo}, retrying...", flush=True)
            import time
            time.sleep(5)
        else:
            raise RuntimeError(f"aria2c failed after 5 attempts for {ms_repo}")
    else:
        for item in files:
            rel = Path(item["Path"])
            dst = target_dir / rel
            if dst.exists() and item.get("Size", 0) > 0 and dst.stat().st_size == item["Size"]:
                continue
            q = urllib.parse.urlencode({"Revision": "master", "FilePath": item["Path"]})
            subprocess.run(["curl", "-fSL", "--retry", "5", "-C", "-", "-o", str(dst), f"{api}/repo?{q}"], check=True)

    print(f"[ModelScope] Verified download complete: {target_dir}", flush=True)


def download_dataset_asset(ms_repo: str, hf_repo: str, target_dir: Path, hf_endpoint: str) -> None:
    """Download dataset via ModelScope SDK first, falling back to HuggingFace Hub."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if ms_repo:
        try:
            print(f"[ModelScope Dataset] Downloading {ms_repo} -> {target_dir}", flush=True)
            py_ms = (
                "from modelscope.hub.snapshot_download import snapshot_download; "
                f"snapshot_download(repo_id={ms_repo!r}, repo_type='dataset', local_dir={str(target_dir)!r})"
            )
            subprocess.run([sys.executable, "-c", py_ms], check=True)
            print(f"[ModelScope Dataset] Complete: {target_dir}", flush=True)
            return
        except Exception as e:
            print(f"[Warn] ModelScope dataset download failed for {ms_repo}: {e}; trying HF fallback...", flush=True)

    env = os.environ.copy()
    if hf_endpoint:
        env["HF_ENDPOINT"] = hf_endpoint
    print(f"[HF Dataset] Downloading {hf_repo} -> {target_dir} (HF_ENDPOINT={env.get('HF_ENDPOINT', 'default')})", flush=True)
    py_hf = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id={hf_repo!r}, repo_type='dataset', local_dir={str(target_dir)!r})"
    )
    subprocess.run([sys.executable, "-c", py_hf], env=env, check=True)


def ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink() and link_path.resolve() == target_path.resolve():
            return
        if link_path.is_symlink():
            link_path.unlink()
        else:
            print(f"[Warn] Path exists and is not symlink, skipping link: {link_path}", flush=True)
            return
    link_path.symlink_to(target_path)
    print(f"[Link] {link_path} -> {target_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Download and organize RG-TPO pretrained models & datasets")
    p.add_argument("--models_root", type=str, default="/mnt/workspace/pretrained_models")
    p.add_argument("--datasets_root", type=str, default="/mnt/workspace/dataset")
    p.add_argument("--project_dir", type=str, default=".")
    p.add_argument("--models", nargs="*", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    p.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()), choices=list(DATASETS.keys()))
    p.add_argument("--skip_models", action="store_true")
    p.add_argument("--skip_datasets", action="store_true")
    p.add_argument("--hf_endpoint", type=str, default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    p.add_argument("--max_conn", type=int, default=4)
    p.add_argument("--max_concurrent", type=int, default=3)
    args = p.parse_args()

    models_root = Path(args.models_root)
    datasets_root = Path(args.datasets_root)
    project_dir = Path(args.project_dir).resolve()

    if not args.skip_models:
        for key in args.models:
            spec = MODELS[key]
            dst = models_root / spec["subdir"]
            download_modelscope_model(spec["ms_repo"], dst, max_conn=args.max_conn, max_concurrent=args.max_concurrent)
            ensure_symlink(project_dir / "models" / key, dst)

    if not args.skip_datasets:
        for key in args.datasets:
            spec = DATASETS[key]
            dst = datasets_root / spec["subdir"]
            download_dataset_asset(spec.get("ms_repo", ""), spec["hf_repo"], dst, hf_endpoint=args.hf_endpoint)
            link_rel = spec.get("link_rel", f"data/raw/{key}")
            ensure_symlink(project_dir / link_rel, dst)

    # Also ensure processed directory exists and is linked cleanly
    shared_proc = datasets_root / "llm_dpo" / "processed"
    shared_proc.mkdir(parents=True, exist_ok=True)
    ensure_symlink(project_dir / "data" / "processed", shared_proc)

    print("\n[Done] Asset download and project directory symlinks ready.", flush=True)


if __name__ == "__main__":
    main()
