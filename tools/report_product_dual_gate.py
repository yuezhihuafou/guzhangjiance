#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build product dual-gate summary from StageA/StageB experiment runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tools.report_cwru_multi_seed import _evaluate_run, _load_overall_metrics


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def _resolve_run_dirs(runs_root: Path, prefix: str) -> List[Path]:
    return sorted(
        p for p in runs_root.glob(f"{prefix}*")
        if p.is_dir() and (p / "config.json").exists()
    )


def _metric_or_nan(metrics: Dict[str, float], key: str) -> float:
    try:
        return float(metrics[key])
    except Exception:
        return float("nan")


def _resolve_source_run(run_root: Path, cfg: Dict[str, Any]) -> Tuple[str, str]:
    init_dir_raw = str(cfg.get("init_checkpoint_dir") or "").strip()
    if not init_dir_raw:
        return "scratch", "scratch"
    init_dir = Path(init_dir_raw)
    if not init_dir.is_absolute():
        init_dir = (run_root / init_dir).resolve()
    source_run_dir = init_dir.parent if init_dir.name == "checkpoints" else init_dir
    source_cfg = _read_json(source_run_dir / "config.json")
    source_task = str(source_cfg.get("task", "unknown"))
    if source_task in ("hi", "risk"):
        return source_run_dir.name, f"xjtu_{source_task}_backbone_only"
    return source_run_dir.name, "transferred_unknown"


def _load_stage_a_rows(runs_root: Path, run_root: Path, prefix: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for run_dir in _resolve_run_dirs(runs_root, prefix):
        if not (run_dir / "outputs" / "overall_metrics.csv").exists():
            continue
        cfg = _read_json(run_dir / "config.json")
        metrics = _load_overall_metrics(run_dir)
        rows.append(
            {
                "run_name": run_dir.name,
                "seed": int(cfg.get("seed", -1)),
                "task": str(cfg.get("task", "")),
                "run_role": str(cfg.get("run_role", "")),
                "feature_spec": str(cfg.get("feature_spec", "")),
                "risk_balanced_acc": _metric_or_nan(metrics, "balanced_acc"),
                "risk_auc": _metric_or_nan(metrics, "auc"),
                "hi_mae": _metric_or_nan(metrics, "test_mae"),
                "hi_rmse": _metric_or_nan(metrics, "test_rmse"),
                "checkpoint_dir": str((run_dir / "checkpoints").resolve().relative_to(run_root)),
            }
        )
    return pd.DataFrame(rows)


def _load_stage_b_rows(
    runs_root: Path,
    run_root: Path,
    prefix: str,
    stage_a_df: pd.DataFrame,
    device: torch.device,
    num_workers: int,
) -> pd.DataFrame:
    gate_a_map: Dict[str, Dict[str, Any]] = {}
    if not stage_a_df.empty:
        gate_a_map = {
            str(row.run_name): row._asdict() if hasattr(row, "_asdict") else dict(row._asdict())  # type: ignore[attr-defined]
            for row in stage_a_df.itertuples(index=False)
        }

    rows: List[Dict[str, Any]] = []
    for run_dir in _resolve_run_dirs(runs_root, prefix):
        if not (run_dir / "outputs" / "overall_metrics.csv").exists():
            continue
        cfg = _read_json(run_dir / "config.json")
        overall = _load_overall_metrics(run_dir)
        _file_df, b_file_metrics = _evaluate_run(
            run_dir=run_dir,
            run_root=run_root,
            device=device,
            num_workers=num_workers,
        )
        source_run_name, candidate = _resolve_source_run(run_root=run_root, cfg=cfg)
        gate_a = gate_a_map.get(source_run_name, {})
        stage_a_task = str(gate_a.get("task", "scratch"))
        gate_a_primary = float(gate_a.get("risk_balanced_acc", np.nan)) if stage_a_task == "risk" else float("nan")
        gate_a_secondary = float(gate_a.get("risk_auc", np.nan)) if stage_a_task == "risk" else float("nan")
        if candidate == "scratch":
            gate_a_status = "scratch"
        elif stage_a_task == "risk":
            gate_a_status = "direct_risk_metric"
        elif stage_a_task == "hi":
            gate_a_status = "representation_only"
        else:
            gate_a_status = "unknown"
        rows.append(
            {
                "run_name": run_dir.name,
                "seed": int(cfg.get("seed", -1)),
                "candidate": candidate,
                "source_run_name": source_run_name,
                "source_task": stage_a_task,
                "gate_a_status": gate_a_status,
                "gate_a_primary": gate_a_primary,
                "gate_a_secondary": gate_a_secondary,
                "fault_macro_f1": _metric_or_nan(overall, "fault_macro_f1"),
                "risk_auc": _metric_or_nan(overall, "risk_auc"),
                "b_file_f1": float(b_file_metrics.get("b_file_f1", np.nan)),
                "b_file_precision": float(b_file_metrics.get("b_file_precision", np.nan)),
                "b_file_recall": float(b_file_metrics.get("b_file_recall", np.nan)),
                "feature_spec": str(cfg.get("feature_spec", "")),
                "run_role": str(cfg.get("run_role", "")),
            }
        )
    return pd.DataFrame(rows)


def _first_non_empty(series: pd.Series) -> str:
    for value in series.tolist():
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return ""


def _safe_std(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors="coerce")
    return float(arr.std(ddof=0)) if arr.notna().any() else float("nan")


def _summarize_stage_b(stage_b_df: pd.DataFrame, gate_a_tolerance: float) -> pd.DataFrame:
    grouped_rows: List[Dict[str, Any]] = []
    for candidate, group in stage_b_df.groupby("candidate", sort=False):
        gate_a_vals = pd.to_numeric(group["gate_a_primary"], errors="coerce")
        gate_a_available = gate_a_vals.notna().any()
        grouped_rows.append(
            {
                "candidate": str(candidate),
                "seeds": int(len(group)),
                "source_task": _first_non_empty(group["source_task"]),
                "gate_a_status": _first_non_empty(group["gate_a_status"]),
                "gate_a_primary_mean": float(gate_a_vals.mean()) if gate_a_available else float("nan"),
                "gate_a_primary_std": _safe_std(group["gate_a_primary"]),
                "gate_a_secondary_mean": float(pd.to_numeric(group["gate_a_secondary"], errors="coerce").mean()) if gate_a_available else float("nan"),
                "fault_macro_f1_mean": float(pd.to_numeric(group["fault_macro_f1"], errors="coerce").mean()),
                "fault_macro_f1_std": _safe_std(group["fault_macro_f1"]),
                "b_file_f1_mean": float(pd.to_numeric(group["b_file_f1"], errors="coerce").mean()),
                "b_file_f1_std": _safe_std(group["b_file_f1"]),
                "risk_auc_mean": float(pd.to_numeric(group["risk_auc"], errors="coerce").mean()),
                "source_runs": ",".join(sorted(set(str(x) for x in group["source_run_name"].tolist()))),
            }
        )

    summary_df = pd.DataFrame(grouped_rows)
    if summary_df.empty:
        return summary_df

    available_gate_a = pd.to_numeric(summary_df["gate_a_primary_mean"], errors="coerce")
    max_gate_a = float(available_gate_a.max()) if available_gate_a.notna().any() else float("nan")
    filtered_flags: List[bool] = []
    for row in summary_df.itertuples(index=False):
        gate_a_primary = float(getattr(row, "gate_a_primary_mean"))
        if np.isnan(max_gate_a) or np.isnan(gate_a_primary):
            filtered_flags.append(False)
        else:
            filtered_flags.append(bool(gate_a_primary < (max_gate_a - float(gate_a_tolerance))))
    summary_df["gate_a_filtered"] = filtered_flags
    summary_df["promotion_status"] = np.where(summary_df["gate_a_filtered"], "filtered_gate_a", "eligible")
    summary_df = summary_df.sort_values(
        by=["gate_a_filtered", "fault_macro_f1_mean", "b_file_f1_mean"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    return summary_df


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def _fmt(value: Any) -> str:
    try:
        f = float(value)
    except Exception:
        return str(value)
    if np.isnan(f):
        return "NA"
    return f"{f:.4f}"


def _write_markdown(
    path: Path,
    stage_a_df: pd.DataFrame,
    stage_b_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    stage_a_prefix: str,
    stage_b_prefix: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    promotion = "no-winner"
    if not summary_df.empty:
        eligible = summary_df[summary_df["promotion_status"] == "eligible"]
        if not eligible.empty:
            promotion = str(eligible.iloc[0]["candidate"])
    with path.open("w", encoding="utf-8") as f:
        f.write("# Product Dual-Gate Summary\n\n")
        f.write(f"- stageA_prefix: `{stage_a_prefix}`\n")
        f.write(f"- stageB_prefix: `{stage_b_prefix}`\n")
        f.write(f"- stageA_runs: {len(stage_a_df)}\n")
        f.write(f"- stageB_runs: {len(stage_b_df)}\n")
        f.write(f"- promotion_decision: `{promotion}`\n\n")

        f.write("## StageA Sources\n\n")
        if stage_a_df.empty:
            f.write("- no StageA runs found\n\n")
        else:
            for row in stage_a_df.sort_values(["task", "seed"]).itertuples(index=False):
                f.write(
                    f"- {row.run_name}: task={row.task}, seed={row.seed}, "
                    f"risk_balanced_acc={_fmt(row.risk_balanced_acc)}, risk_auc={_fmt(row.risk_auc)}, "
                    f"hi_mae={_fmt(row.hi_mae)}\n"
                )
            f.write("\n")

        f.write("## StageB Candidates\n\n")
        if summary_df.empty:
            f.write("- no StageB runs found\n\n")
        else:
            for row in summary_df.itertuples(index=False):
                f.write(
                    f"- {row.candidate}: seeds={row.seeds}, gate_a_status={row.gate_a_status}, "
                    f"gate_a_primary_mean={_fmt(row.gate_a_primary_mean)}, "
                    f"fault_macro_f1_mean={_fmt(row.fault_macro_f1_mean)}, "
                    f"b_file_f1_mean={_fmt(row.b_file_f1_mean)}, "
                    f"promotion_status={row.promotion_status}\n"
                )
            f.write("\n")

        f.write("## Decision\n\n")
        if promotion == "no-winner":
            f.write("- 暂无可推广正式模型\n")
        else:
            winner = summary_df[summary_df["candidate"] == promotion].iloc[0]
            f.write(
                f"- promoted candidate: `{promotion}` "
                f"(fault_macro_f1_mean={_fmt(winner['fault_macro_f1_mean'])}, "
                f"b_file_f1_mean={_fmt(winner['b_file_f1_mean'])})\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build product dual-gate summary.")
    parser.add_argument("--runs_root", type=str, default="experiments/runs")
    parser.add_argument("--stageA_prefix", type=str, required=True)
    parser.add_argument("--stageB_prefix", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--gate_a_tolerance", type=float, default=0.02)
    parser.add_argument("--out_csv", type=str, default="experiments/reports/product_dual_gate_summary.csv")
    parser.add_argument("--out_md", type=str, default="experiments/reports/product_dual_gate_summary.md")
    args = parser.parse_args()

    run_root = Path.cwd().resolve()
    runs_root = (run_root / args.runs_root).resolve()
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    stage_a_df = _load_stage_a_rows(runs_root=runs_root, run_root=run_root, prefix=str(args.stageA_prefix))
    stage_b_df = _load_stage_b_rows(
        runs_root=runs_root,
        run_root=run_root,
        prefix=str(args.stageB_prefix),
        stage_a_df=stage_a_df,
        device=device,
        num_workers=int(args.num_workers),
    )
    summary_df = _summarize_stage_b(stage_b_df=stage_b_df, gate_a_tolerance=float(args.gate_a_tolerance))

    _write_csv((run_root / args.out_csv).resolve(), summary_df)
    _write_markdown(
        path=(run_root / args.out_md).resolve(),
        stage_a_df=stage_a_df,
        stage_b_df=stage_b_df,
        summary_df=summary_df,
        stage_a_prefix=str(args.stageA_prefix),
        stage_b_prefix=str(args.stageB_prefix),
    )

    print(f"[DUAL_GATE] stageA_runs={len(stage_a_df)} stageB_runs={len(stage_b_df)}")
    print(f"[DUAL_GATE] wrote csv: {(run_root / args.out_csv).resolve()}")
    print(f"[DUAL_GATE] wrote md : {(run_root / args.out_md).resolve()}")


if __name__ == "__main__":
    main()
