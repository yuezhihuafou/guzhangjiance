#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run train.py matrix jobs from a JSON plan with resume/log support."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List


def _has_flag(args: Iterable[str], flag: str) -> bool:
    return any(str(x) == flag for x in args)


def _load_plan(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    if not isinstance(plan, dict):
        raise ValueError(f"plan must be an object: {path}")
    required = ["script", "runs_root", "run_prefix", "epochs", "seeds", "common_args", "variants"]
    for k in required:
        if k not in plan:
            raise ValueError(f"missing required key in plan: {k}")
    return plan


def _build_command(
    python_exec: str,
    script: str,
    common_args: List[str],
    variant_args: List[str],
    run_name: str,
    seed: int,
    epochs: int,
    runs_root: str,
) -> List[str]:
    format_vars = {
        "prefix": str(run_name.split("_s")[0]) if "_s" in run_name else str(run_name),
        "run_name": str(run_name),
        "seed": int(seed),
        "epochs": int(epochs),
        "runs_root": str(runs_root),
    }

    def _fmt(items: List[str]) -> List[str]:
        out: List[str] = []
        for item in items:
            text = str(item)
            try:
                out.append(text.format(**format_vars))
            except Exception:
                out.append(text)
        return out

    cmd: List[str] = [python_exec, script]
    cmd.extend(_fmt(common_args))
    cmd.extend(_fmt(variant_args))
    if not _has_flag(cmd, "--seed"):
        cmd.extend(["--seed", str(seed)])
    if not _has_flag(cmd, "--epochs"):
        cmd.extend(["--epochs", str(epochs)])
    if not _has_flag(cmd, "--runs_root"):
        cmd.extend(["--runs_root", runs_root])
    if not _has_flag(cmd, "--run_name"):
        cmd.extend(["--run_name", run_name])
    return cmd


def _stream_run(cmd: List[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write(f"# start: {datetime.now().isoformat()}\n")
        f.write(" ".join(cmd) + "\n\n")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
        code = int(proc.wait())
        f.write(f"\n# end: {datetime.now().isoformat()} code={code}\n")
        return code


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matrix experiments from JSON plan.")
    parser.add_argument("--plan", type=str, required=True, help="Path to plan json.")
    parser.add_argument("--python_exec", type=str, default=sys.executable, help="Python executable.")
    parser.add_argument("--resume", action="store_true", help="Skip runs with done file.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands only.")
    parser.add_argument("--fail_fast", action="store_true", help="Stop on first failure.")
    parser.add_argument("--max_runs", type=int, default=None, help="Optional hard limit.")
    args = parser.parse_args()

    plan_path = Path(args.plan).resolve()
    plan = _load_plan(plan_path)

    script = str(plan["script"])
    runs_root = str(plan["runs_root"])
    run_prefix = str(plan["run_prefix"])
    run_name_template = str(plan.get("run_name_template", "{prefix}_{variant}_s{seed}_e{epochs}"))
    done_relpath = str(plan.get("done_relpath", "outputs/overall_metrics.csv"))
    log_dir = Path(str(plan.get("log_dir", "experiments/logs/matrix")))
    epochs = int(plan["epochs"])
    seeds = [int(s) for s in plan["seeds"]]
    common_args = [str(x) for x in plan["common_args"]]
    variants = plan["variants"]
    if not isinstance(variants, list) or len(variants) == 0:
        raise ValueError("plan.variants must be a non-empty list")

    jobs: List[Dict[str, str]] = []
    for variant in variants:
        if not isinstance(variant, dict):
            raise ValueError("each variant must be an object")
        name = str(variant.get("name", "")).strip()
        if not name:
            raise ValueError("variant.name is required")
        v_args = [str(x) for x in variant.get("args", [])]
        for seed in seeds:
            run_name = run_name_template.format(
                prefix=run_prefix,
                variant=name,
                seed=seed,
                epochs=epochs,
            )
            done_file = Path(runs_root) / run_name / done_relpath
            log_file = log_dir / f"{run_name}.log"
            cmd = _build_command(
                python_exec=str(args.python_exec),
                script=script,
                common_args=common_args,
                variant_args=v_args,
                run_name=run_name,
                seed=seed,
                epochs=epochs,
                runs_root=runs_root,
            )
            jobs.append(
                {
                    "run_name": run_name,
                    "variant": name,
                    "seed": str(seed),
                    "done_file": str(done_file),
                    "log_file": str(log_file),
                    "cmd": cmd,
                }
            )

    if args.max_runs is not None and args.max_runs > 0:
        jobs = jobs[: int(args.max_runs)]

    total = len(jobs)
    skipped = 0
    failed = 0
    done = 0
    print(f"[MATRIX] plan={plan_path}")
    print(f"[MATRIX] total_jobs={total}")

    for idx, job in enumerate(jobs, start=1):
        run_name = job["run_name"]
        done_file = Path(job["done_file"])
        log_file = Path(job["log_file"])
        cmd = job["cmd"]
        if args.resume and done_file.exists():
            skipped += 1
            print(f"[{idx}/{total}] [SKIP] {run_name} (exists: {done_file})")
            continue
        print(f"[{idx}/{total}] [RUN] {run_name}")
        print(" ".join(cmd))
        if args.dry_run:
            done += 1
            continue
        code = _stream_run(cmd=cmd, log_path=log_file)
        if code == 0:
            done += 1
            print(f"[{idx}/{total}] [OK] {run_name}")
        else:
            failed += 1
            print(f"[{idx}/{total}] [FAIL] {run_name} code={code}")
            if args.fail_fast:
                break

    print("")
    print("[MATRIX] finished")
    print(f"[MATRIX] success={done} skipped={skipped} failed={failed} total={total}")
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
