#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarize matrix runs and validate contract artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _read_metrics_csv(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not path.exists():
        return out
    try:
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = str(row.get("metric", "")).strip()
                val = row.get("value", "")
                if not key:
                    continue
                try:
                    out[key] = float(val)
                except Exception:
                    continue
    except Exception:
        return out
    return out


def _parse_variant_seed(run_name: str) -> Tuple[str, Optional[int]]:
    # expected shape: <prefix>_<variant>_s<seed>_e<epochs>
    parts = run_name.split("_")
    seed = None
    for p in parts:
        if p.startswith("s") and p[1:].isdigit():
            seed = int(p[1:])
            break
    variant = run_name
    marker = "_s"
    pos = run_name.rfind(marker)
    if pos > 0:
        variant = run_name[:pos]
    return variant, seed


def _validate_contract(contract: Optional[Dict[str, Any]]) -> Tuple[int, str]:
    if contract is None:
        return 1, "missing task_contract.json"
    required = [
        "contract_version",
        "data_source",
        "task",
        "risk_semantics",
        "split_mode",
        "multi_heads",
        "label_schema",
        "warnings",
    ]
    missing = [k for k in required if k not in contract]
    if missing:
        return 1, f"task_contract missing keys: {','.join(missing)}"
    warnings = contract.get("warnings", [])
    if isinstance(warnings, list):
        return len(warnings), ""
    return 1, "task_contract warnings is not list"


def _validate_manifest(manifest: Optional[Dict[str, Any]]) -> str:
    if manifest is None:
        return "missing manifest.json"
    required = [
        "manifest_version",
        "created_at",
        "run_name",
        "task",
        "data_source",
        "model_signature",
        "head_signature",
        "contract_ref",
    ]
    missing = [k for k in required if k not in manifest]
    if missing:
        return f"manifest missing keys: {','.join(missing)}"
    return ""


def _validate_data_manifest(data_manifest: Optional[Dict[str, Any]]) -> str:
    if data_manifest is None:
        return "missing data_manifest.json"
    required = [
        "manifest_version",
        "created_at",
        "data_source",
        "split_mode",
        "feature_spec",
        "train_source_hash",
        "split_source_hash",
        "splits",
    ]
    missing = [k for k in required if k not in data_manifest]
    if missing:
        return f"data_manifest missing keys: {','.join(missing)}"
    if not isinstance(data_manifest.get("splits"), list):
        return "data_manifest splits is not list"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize matrix runs with contract health checks.")
    parser.add_argument("--runs_root", type=str, default="experiments/runs")
    parser.add_argument("--run_prefix", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="experiments/reports")
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    runs_root = Path(args.runs_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(
        p for p in runs_root.glob(f"{args.run_prefix}*")
        if p.is_dir() and (p / "config.json").exists()
    )
    if not run_dirs:
        raise SystemExit(f"no run dirs found in {runs_root} with prefix {args.run_prefix}")

    rows: List[Dict[str, Any]] = []
    for run_dir in run_dirs:
        run_name = run_dir.name
        variant, seed = _parse_variant_seed(run_name)
        cfg = _read_json(run_dir / "config.json") or {}
        metrics = _read_metrics_csv(run_dir / "outputs" / "overall_metrics.csv")
        task_contract = _read_json(run_dir / "outputs" / "task_contract.json")
        data_manifest = _read_json(run_dir / "outputs" / "data_manifest.json")
        manifest = _read_json(run_dir / "checkpoints" / "manifest.json")

        warning_count, contract_error = _validate_contract(task_contract)
        data_manifest_error = _validate_data_manifest(data_manifest)
        manifest_error = _validate_manifest(manifest)
        status = "ok"
        notes: List[str] = []
        if contract_error:
            status = "warn"
            notes.append(contract_error)
        if data_manifest_error:
            status = "warn"
            notes.append(data_manifest_error)
        if manifest_error:
            status = "warn"
            notes.append(manifest_error)
        if warning_count > 0:
            status = "warn"
            notes.append(f"contract_warnings={warning_count}")

        rows.append(
            {
                "run_name": run_name,
                "variant": variant,
                "seed": seed if seed is not None else cfg.get("seed"),
                "task": cfg.get("task", ""),
                "data_source": cfg.get("data_source", ""),
                "fault_macro_f1": metrics.get("fault_macro_f1", float("nan")),
                "fault_acc": metrics.get("fault_acc", float("nan")),
                "risk_auc": metrics.get("risk_auc", float("nan")),
                "risk_pr_auc": metrics.get("risk_pr_auc", float("nan")),
                "contract_present": int(task_contract is not None),
                "data_manifest_present": int(data_manifest is not None),
                "manifest_present": int(manifest is not None),
                "contract_warning_count": warning_count,
                "status": status,
                "notes": " | ".join(notes),
            }
        )

    rows.sort(
        key=lambda r: (
            1 if r["fault_macro_f1"] != r["fault_macro_f1"] else 0,  # nan last
            -(r["fault_macro_f1"] if r["fault_macro_f1"] == r["fault_macro_f1"] else -1e9),
        )
    )

    csv_path = out_dir / f"{args.run_prefix}_run_health.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    md_path = out_dir / f"{args.run_prefix}_summary.md"
    top_k = max(1, int(args.top_k))
    top_rows = rows[: min(top_k, len(rows))]
    n_warn = sum(1 for r in rows if r["status"] != "ok")
    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# Matrix Summary: {args.run_prefix}\n\n")
        f.write(f"- runs_root: `{runs_root}`\n")
        f.write(f"- total_runs: {len(rows)}\n")
        f.write(f"- warn_runs: {n_warn}\n")
        f.write(f"- generated: `{csv_path}`\n\n")
        f.write("## Top Runs (by fault_macro_f1)\n\n")
        for r in top_rows:
            f.write(
                f"- {r['run_name']}: fault_macro_f1={r['fault_macro_f1']}, "
                f"risk_auc={r['risk_auc']}, status={r['status']}\n"
            )
        if n_warn > 0:
            f.write("\n## Warn Runs\n\n")
            for r in rows:
                if r["status"] == "ok":
                    continue
                f.write(f"- {r['run_name']}: {r['notes']}\n")

    print(f"[SUMMARY] wrote csv: {csv_path}")
    print(f"[SUMMARY] wrote md : {md_path}")
    print(f"[SUMMARY] runs={len(rows)} warn={n_warn}")


if __name__ == "__main__":
    main()
