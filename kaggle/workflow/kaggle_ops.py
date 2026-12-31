#!/usr/bin/env python3
"""Reusable Kaggle Operations Utility for ML-CUT-AHO.

Supports:
  - assess            : Recommend local laptop vs. Kaggle CPU/GPU based on workload size.
  - status            : Check current remote Kaggle kernel status once.
  - monitor           : Poll kernel status every --interval seconds until terminal state.
  - download-validate : Download kernel outputs and validate against output_manifest.json.

Never reads, prints, or logs Kaggle API tokens or credentials.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


KAGGLE_BIN = shutil.which("kaggle") or "/home/mohammad/.local/bin/kaggle"
TERMINAL_KEYWORDS = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _run_kaggle(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run([KAGGLE_BIN] + args, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def cmd_assess(args: argparse.Namespace) -> int:
    total_steps = int(args.n_steps) * int(args.n_cases)
    n_cut = int(args.n_cut)
    # Conservative heuristic: heavy if matrix >= 80 with >= 200k total steps, or >= 500k steps
    heavy = (n_cut >= 80 and total_steps >= 200_000) or (total_steps >= 500_000) or (n_cut >= 120 and total_steps >= 100_000)
    target = "kaggle_cpu" if heavy else "local_laptop"
    if args.workload == "nn_gpu":
        target = "kaggle_gpu"
    report = {
        "n_cut": n_cut,
        "n_steps_per_case": int(args.n_steps),
        "n_cases": int(args.n_cases),
        "total_steps": total_steps,
        "workload": args.workload,
        "recommended_target": target,
        "rationale": (
            "Dense matrix eigensolver + RK4 is CPU-oriented; offload to Kaggle 4-core CPU to protect laptop thermals."
            if target == "kaggle_cpu"
            else (
                "Large neural-network training benefits from Kaggle GPU."
                if target == "kaggle_gpu"
                else "Lightweight workload safe for local laptop execution."
            )
        ),
    }
    print(json.dumps(report, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    rc, out = _run_kaggle(["kernels", "status", args.kernel_id])
    print(f"[{_utc_now()}] {out}")
    return rc


def cmd_monitor(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    log_path = Path(args.log_file) if args.log_file else None
    while True:
        rc, out = _run_kaggle(["kernels", "status", args.kernel_id])
        line = f"[{_utc_now()}] rc={rc} | {out}"
        print(line, flush=True)
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        upper = out.upper()
        if rc == 0 and any(tok in upper for tok in TERMINAL_KEYWORDS):
            return 0 if "COMPLETE" in upper else 2
        if time.monotonic() - t0 >= float(args.timeout):
            print(f"[{_utc_now()}] Monitor timeout reached ({args.timeout}s).", flush=True)
            return 3
        time.sleep(float(args.interval))


def cmd_download_validate(args: argparse.Namespace) -> int:
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        rc, out = _run_kaggle(["kernels", "output", args.kernel_id, "-p", str(dest)])
        print(out, flush=True)
        if rc != 0:
            print(f"ERROR: kaggle kernels output failed with rc={rc}", file=sys.stderr)
            return rc

    # Locate output_manifest.json (directly or inside a single subdir)
    manifests = sorted(dest.rglob("output_manifest.json"))
    if not manifests:
        print(f"ERROR: No output_manifest.json found under {dest}", file=sys.stderr)
        return 1
    manifest_path = manifests[0]
    base_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    verified: list[str] = []
    for rel, meta in manifest.get("files", {}).items():
        fp = base_dir / rel
        if not fp.is_file():
            errors.append(f"MISSING: {rel}")
            continue
        size = fp.stat().st_size
        if size == 0:
            errors.append(f"EMPTY: {rel}")
            continue
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if meta.get("sha256") and sha != meta["sha256"]:
            errors.append(f"SHA256_MISMATCH: {rel} (got {sha[:12]}, expected {meta['sha256'][:12]})")
            continue
        if fp.suffix == ".json":
            try:
                json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"INVALID_JSON: {rel} ({exc})")
                continue
        elif fp.suffix == ".csv":
            try:
                with fp.open("r", encoding="utf-8") as fh:
                    rows = list(csv.reader(fh))
                if len(rows) < 2:
                    errors.append(f"CSV_TOO_SHORT: {rel} ({len(rows)} rows)")
                    continue
            except Exception as exc:
                errors.append(f"INVALID_CSV: {rel} ({exc})")
                continue
        verified.append(rel)

    summary = {
        "validated_utc": _utc_now(),
        "kernel_id": args.kernel_id,
        "base_dir": str(base_dir),
        "manifest_status": manifest.get("status"),
        "verified_count": len(verified),
        "error_count": len(errors),
        "verified_files": verified,
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Reusable Kaggle workflow helper for ML-CUT-AHO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_assess = sub.add_parser("assess", help="Assess local vs. Kaggle execution target")
    p_assess.add_argument("--n-cut", type=int, required=True)
    p_assess.add_argument("--n-steps", type=int, required=True)
    p_assess.add_argument("--n-cases", type=int, default=1)
    p_assess.add_argument("--workload", choices=("matrix_cpu", "nn_gpu"), default="matrix_cpu")
    p_assess.set_defaults(func=cmd_assess)

    p_stat = sub.add_parser("status", help="Check remote Kaggle kernel status once")
    p_stat.add_argument("kernel_id")
    p_stat.set_defaults(func=cmd_status)

    p_mon = sub.add_parser("monitor", help="Monitor remote Kaggle kernel until terminal state")
    p_mon.add_argument("kernel_id")
    p_mon.add_argument("--interval", type=int, default=360, help="Polling interval in seconds (default 360)")
    p_mon.add_argument("--timeout", type=int, default=43200, help="Max monitor duration in seconds")
    p_mon.add_argument("--log-file", type=str, default=None)
    p_mon.set_defaults(func=cmd_monitor)

    p_dl = sub.add_parser("download-validate", help="Download and checksum-validate Kaggle outputs")
    p_dl.add_argument("kernel_id")
    p_dl.add_argument("--dest", type=str, required=True)
    p_dl.add_argument("--skip-download", action="store_true")
    p_dl.set_defaults(func=cmd_download_validate)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
