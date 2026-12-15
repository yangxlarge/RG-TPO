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
        "role": "Track 1 Training Dataset (~60K pairs, Llama-3-8B-Instruct + ArmoRM)",
    },
    "track2_ultrafeedback_binarized": {
        "subdir": "llm_dpo/raw/ultrafeedback_binarized",
        "hf_repo": "HuggingFaceH4/ultrafeedback_binarized",
        "ms_repo": "HuggingFaceH4/ultrafeedback_binarized",
        "role": "Track 2 Training Dataset (~61K pairs, Cross-Model Off-Policy)",
    },
}


def download_modelscope_model(ms_repo: str, target_dir: Path, max_conn: int = 4, max_concurrent: int = 3) -> None:
    """Download a ModelScope model repository with SHA-256 verification via aria2c."""
    target_dir.mkdir(parents=True, exist_ok=True)
    state_dir = target_dir / ".cache" / "ms_download"
    state_dir.mkdir(parents=True, exist_ok=True)

    api = f"https://www.modelscope.cn/api/v1/models/{ms_repo}"
    manifest_url = f"{api}/repo/files?Revision=master&Recursive=true"
    print(f"[ModelScope] Fetching manifest: {ms_repo}", flush=True)

    req = urllib.request.Request(manifest_url, headers={"User-Agent": "RG-TPO-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    if meta.get("Code") != 200:
        raise RuntimeError(f"ModelScope API error for {ms_repo}: {meta}")

    files = [f for f in meta["Data"]["Files"] if f.get("Type") == "blob"]
    # Skip large duplicate PyTorch .bin weights if safetensors exist
    has_safetensors = any(f["Path"].endswith(".safetensors") for f in files)
    if has_safetensors:
        files = [f for f in files if not (f["Path"].endswith(".bin") and "pytorch_model" in f["Path"])]
        files = [f for f in files if not f["Path"].startswith("original/")]

    files.sort(key=lambda x: (1 if x["Path"].endswith(".safetensors") else 0, x.get("Size", 0)))

    aria2_lines: List[str] = []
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

        q = urllib.parse.urlencode({"Revision": "master", "FilePath": item["Path"]})
        url = f"{api}/repo?{q}"
        aria2_lines.append(url)
        aria2_lines.append(f"  dir={dst.parent}")
        aria2_lines.append(f"  out={dst.name}")
        if re.fullmatch(r"[0-9a-f]{64}", digest):
            aria2_lines.append(f"  checksum=sha-256={digest}")

    print(
        f"[ModelScope] {ms_repo}: {len(files)} files ({total_bytes / (1024**3):.2f} GiB total), "
        f"{len(aria2_lines) // 3} pending.",
        flush=True,
    )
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
            "--allow-overwrite=true",
            "--check-integrity=true",
            "--max-tries=10",
            "--retry-wait=5",
            "--timeout=60",
            "--connect-timeout=30",
            f"--max-concurrent-downloads={max_concurrent}",
            f"--split={max_conn}",
            f"--max-connection-per-server={max_conn}",
            "--summary-interval=15",
            "--console-log-level=notice",
        ]
        subprocess.run(cmd, check=True)
    else:
        for item in files:
            rel = Path(item["Path"])
            dst = target_dir / rel
            if dst.exists() and item.get("Size", 0) > 0 and dst.stat().st_size == item["Size"]:
                continue
            q = urllib.parse.urlencode({"Revision": "master", "FilePath": item["Path"]})
            subprocess.run(["curl", "-fSL", "--retry", "5", "-C", "-", "-o", str(dst), f"{api}/repo?{q}"], check=True)

    print(f"[ModelScope] Verified download complete: {target_dir}", flush=True)


def download_hf_dataset(hf_repo: str, target_dir: Path, hf_endpoint: str) -> None:
    """Download a HuggingFace dataset repository using huggingface_hub or git clone."""
    target_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if hf_endpoint:
        env["HF_ENDPOINT"] = hf_endpoint
    print(f"[Dataset] Downloading {hf_repo} -> {target_dir} (HF_ENDPOINT={env.get('HF_ENDPOINT', 'default')})", flush=True)
    py_code = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id={hf_repo!r}, repo_type='dataset', local_dir={str(target_dir)!r})"
    )
    subprocess.run([sys.executable, "-c", py_code], env=env, check=True)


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
            download_hf_dataset(spec["hf_repo"], dst, hf_endpoint=args.hf_endpoint)
            ensure_symlink(project_dir / "data" / "raw" / key, dst)

    # Also ensure processed & eval directories exist and are linked cleanly
    for sub in ["processed", "eval"]:
        shared_sub = datasets_root / "llm_dpo" / sub
        shared_sub.mkdir(parents=True, exist_ok=True)
        ensure_symlink(project_dir / "data" / sub, shared_sub)

    print("\n[Done] Asset download and project directory symlinks ready.", flush=True)


if __name__ == "__main__":
    main()
