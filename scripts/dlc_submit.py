#!/usr/bin/env python3
"""Safe, own-job-only PAI-DLC 8-GPU launcher for RG-TPO & baselines.

Reads cluster-specific settings (WorkspaceId, ResourceId, Image, DataSources,
UserVpc, Settings) from a gitignored local JSON file (`--config`) so internal
cloud IDs are never committed to version control.

Every submitted job is registered in `dlc_runs/<name>/submitted.json`.
Mutating operations (`stop`) strictly verify that the target JobId was created
by this project and recorded in `dlc_runs/`.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import re
import shlex
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore")

REPO_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_DIR / "dlc_runs"
ALIYUN_CONFIG = Path("/root/.aliyun/config.json")


def dlc_api_call(
    method: str,
    uri: str,
    body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from aliyunsdkcore.client import AcsClient
    from aliyunsdkcore.request import CommonRequest

    cfg = json.loads(ALIYUN_CONFIG.read_text(encoding="utf-8"))
    profile = next(
        (p for p in cfg.get("profiles", []) if p.get("mode") == "CredentialsURI"),
        None,
    )
    if not profile or not profile.get("credentials_uri"):
        raise RuntimeError(f"Missing CredentialsURI profile in {ALIYUN_CONFIG}")

    region = profile.get("region_id", "cn-shanghai")
    with urllib.request.urlopen(profile["credentials_uri"], timeout=5) as resp:
        cred = json.loads(resp.read().decode("utf-8"))

    client = AcsClient(
        cred["AccessKeyId"],
        cred["AccessKeySecret"],
        region,
        auto_retry=False,
    )
    req = CommonRequest()
    req.set_accept_format("json")
    req.set_domain(f"pai-dlc.{region}.aliyuncs.com")
    req.set_version("2020-12-03")
    req.set_protocol_type("https")
    req.set_method(method)
    req.set_uri_pattern(uri)
    req.set_connect_timeout(10)
    req.set_read_timeout(30)
    req.add_header("x-acs-security-token", cred["SecurityToken"])
    req.add_header("Content-Type", "application/json")
    for k, v in (params or {}).items():
        req.add_query_param(k, str(v))
    if body is not None:
        req.set_content(json.dumps(body).encode("utf-8"))
    return json.loads(client.do_action_with_exception(req).decode("utf-8"))


def _launcher_for(track: str, method: str) -> str:
    if track not in {"track1", "track2"}:
        raise ValueError(f"Unsupported track={track!r}")
    if method == "rg_tpo":
        return f"scripts/launch_{track}_rg_tpo.sh"
    if method in {"dpo", "simpo", "alphapo"}:
        return f"scripts/launch_{track}_baselines.sh"
    raise ValueError(f"Unsupported method={method!r}")


def _build_payload(
    cluster_cfg: Dict[str, Any],
    *,
    name: str,
    track: str,
    method: str,
    num_gpus: int,
    save_steps: int,
    eval_steps: int,
    run_forever: bool,
    epochs: float,
    seed: int,
    extra_env: Dict[str, str],
) -> tuple[Dict[str, Any], Path, Path]:
    launcher = _launcher_for(track, method)
    repo_str = str(cluster_cfg.get("RepoDir") or REPO_DIR)
    log_path = Path(repo_str) / "logs" / f"{name}.log"
    out_dir = Path(repo_str) / "outputs" / name

    env_map: Dict[str, str] = {
        "NUM_GPUS": str(num_gpus),
        "SAVE_STEPS": str(save_steps),
        "EVAL_STEPS": str(eval_steps),
        "RUN_FOREVER": "1" if run_forever else "0",
        "EPOCHS": str(epochs),
        "SEED": str(seed),
        "RUN_NAME": name,
        "OUTPUT_DIR": str(out_dir),
    }
    if method != "rg_tpo":
        env_map["METHOD"] = method
    env_map.update(extra_env)

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_map.items())
    alias_cmd = ""
    mount_alias = cluster_cfg.get("MountAlias")
    mount_target = (cluster_cfg.get("DataSources") or [{}])[0].get("MountPath", "").rstrip("/")
    if mount_alias and mount_target and mount_alias.rstrip("/") != mount_target:
        ma = mount_alias.rstrip("/")
        ma_parent = str(Path(ma).parent)
        alias_cmd = (
            f"if [ ! -e {shlex.quote(ma)} ] && [ -d {shlex.quote(mount_target)} ]; then "
            f"mkdir -p {shlex.quote(ma_parent)} && ln -s {shlex.quote(mount_target)} {shlex.quote(ma)}; fi; "
        )
    inner_cmd = (
        f"set -o pipefail; "
        f"{alias_cmd}"
        f"cd {shlex.quote(repo_str)} && "
        f"mkdir -p logs outputs && "
        f"env {env_prefix} bash {shlex.quote(launcher)} 2>&1 | tee -a {shlex.quote(str(log_path))}"
    )
    user_command = f"bash -lc {shlex.quote(inner_cmd)}"

    job_spec = copy.deepcopy(cluster_cfg["JobSpecs"][0])
    job_spec["PodCount"] = 1
    job_spec.setdefault("ResourceConfig", {})["GPU"] = str(num_gpus)

    payload: Dict[str, Any] = {
        "DisplayName": name,
        "JobType": cluster_cfg.get("JobType", "PyTorchJob"),
        "WorkspaceId": cluster_cfg["WorkspaceId"],
        "ResourceId": cluster_cfg["ResourceId"],
        "Priority": cluster_cfg.get("Priority", 9),
        "JobSpecs": [job_spec],
        "DataSources": copy.deepcopy(cluster_cfg["DataSources"]),
        "UserVpc": copy.deepcopy(cluster_cfg["UserVpc"]),
        "Settings": copy.deepcopy(cluster_cfg.get("Settings", {})),
        "UserCommand": user_command,
        "Envs": {
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_MODE": "disabled",
            "NCCL_DEBUG": "WARN",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        },
    }
    return payload, log_path, out_dir


def _load_registered_jobs() -> Dict[str, Dict[str, Any]]:
    jobs: Dict[str, Dict[str, Any]] = {}
    if not RUNS_DIR.exists():
        return jobs
    for p in sorted(RUNS_DIR.glob("*/submitted.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        jobs[rec["name"]] = rec
    return jobs


def cmd_submit(args: argparse.Namespace) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,64}", args.name):
        raise SystemExit(f"Invalid job name {args.name!r}: use 3-64 chars of [A-Za-z0-9_.-]")

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"Cluster config file not found: {cfg_path}")
    cluster_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    extra_env: Dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"Invalid --env {item!r}, expected KEY=VALUE")
        k, v = item.split("=", 1)
        extra_env[k.strip()] = v

    payload, log_path, out_dir = _build_payload(
        cluster_cfg,
        name=args.name,
        track=args.track,
        method=args.method,
        num_gpus=args.gpus,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        run_forever=not args.finite,
        epochs=args.epochs,
        seed=args.seed,
        extra_env=extra_env,
    )

    state_dir = RUNS_DIR / args.name
    submitted_path = state_dir / "submitted.json"
    if submitted_path.exists():
        existing = json.loads(submitted_path.read_text(encoding="utf-8"))
        raise SystemExit(
            f"Refusing to resubmit: {args.name} already registered as JobId={existing.get('job_id')}"
        )

    payload_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    payload_sha = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()

    if args.dry_run:
        print("=== DRY RUN PAYLOAD ===")
        print(payload_text)
        return

    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "create_payload.json").write_text(payload_text, encoding="utf-8")

    resp = dlc_api_call("POST", "/api/v1/jobs", body=payload)
    job_id = resp.get("JobId")
    if not job_id:
        raise RuntimeError(f"Unexpected PAI-DLC response without JobId: {resp}")

    record = {
        "name": args.name,
        "job_id": job_id,
        "track": args.track,
        "method": args.method,
        "gpus": args.gpus,
        "save_steps": args.save_steps,
        "run_forever": not args.finite,
        "log_path": str(log_path),
        "output_dir": str(out_dir),
        "payload_sha256": payload_sha,
        "submitted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    submitted_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    detail = dlc_api_call("GET", f"/api/v1/jobs/{job_id}")
    (state_dir / "last_status.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "job_id": job_id,
                "name": args.name,
                "status": detail.get("Status"),
                "reason": detail.get("ReasonCode"),
                "log_path": str(log_path),
                "output_dir": str(out_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_status(args: argparse.Namespace) -> None:
    jobs = _load_registered_jobs()
    if args.name:
        if args.name not in jobs:
            raise SystemExit(f"Unknown registered job name: {args.name}")
        jobs = {args.name: jobs[args.name]}
    if not jobs:
        print("No registered DLC jobs in dlc_runs/.")
        return

    for name, rec in jobs.items():
        jid = rec["job_id"]
        detail = dlc_api_call("GET", f"/api/v1/jobs/{jid}")
        pods = detail.get("Pods") or []
        pod_summary = ", ".join(f"{p.get('Status')}" for p in pods) or "none"
        telem_path = Path(rec["output_dir"]) / "telemetry.jsonl"
        last_step = "-"
        if telem_path.is_file():
            lines = [ln for ln in telem_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                last_step = f"step={last.get('step')} ep={last.get('epoch')}"
        print(
            f"{jid} | {str(detail.get('Status')):<10} | pods=[{pod_summary}] | "
            f"{name:<36} | {last_step} | log={rec['log_path']}"
        )


def cmd_stop(args: argparse.Namespace) -> None:
    jobs = _load_registered_jobs()
    target: Optional[Dict[str, Any]] = None
    if args.name and args.name in jobs:
        target = jobs[args.name]
    elif args.job_id:
        target = next((r for r in jobs.values() if r["job_id"] == args.job_id), None)

    if target is None:
        raise SystemExit(
            "Refusing to stop: target is not in this project's registered dlc_runs/*/submitted.json."
        )

    jid = target["job_id"]
    detail = dlc_api_call("GET", f"/api/v1/jobs/{jid}")
    print(f"Stopping own job {jid} ({target['name']}), current status={detail.get('Status')}")
    if detail.get("Status") not in {"Succeeded", "Failed", "Stopped"}:
        dlc_api_call("POST", f"/api/v1/jobs/{jid}/stop")
        time.sleep(1.0)
        detail = dlc_api_call("GET", f"/api/v1/jobs/{jid}")
    print(f"After stop: status={detail.get('Status')} reason={detail.get('ReasonCode')}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Safe PAI-DLC 8-GPU launcher for RG-TPO")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_sub = sub.add_parser("submit", help="Submit a new 8-GPU PAI-DLC training job")
    s_sub.add_argument("--config", required=True, help="Path to local cluster JSON config")
    s_sub.add_argument("--name", required=True, help="Unique DLC DisplayName / run name")
    s_sub.add_argument("--track", required=True, choices=["track1", "track2"])
    s_sub.add_argument("--method", required=True, choices=["dpo", "simpo", "alphapo", "rg_tpo"])
    s_sub.add_argument("--gpus", type=int, default=8)
    s_sub.add_argument("--save-steps", type=int, default=200)
    s_sub.add_argument("--eval-steps", type=int, default=100)
    s_sub.add_argument("--finite", action="store_true", help="Disable --run_forever and use finite epochs")
    s_sub.add_argument("--epochs", type=float, default=1.0)
    s_sub.add_argument("--seed", type=int, default=42)
    s_sub.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env overrides")
    s_sub.add_argument("--dry-run", action="store_true", help="Print payload without submitting")
    s_sub.set_defaults(func=cmd_submit)

    s_st = sub.add_parser("status", help="Inspect status of jobs submitted by this project")
    s_st.add_argument("--name", default="", help="Optional specific run name")
    s_st.set_defaults(func=cmd_status)

    s_stop = sub.add_parser("stop", help="Stop a job submitted by this project (own-job guarded)")
    s_stop.add_argument("--name", default="", help="Registered run name")
    s_stop.add_argument("--job-id", default="", help="Registered JobId")
    s_stop.set_defaults(func=cmd_stop)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
