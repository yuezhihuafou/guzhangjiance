#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate multi-seed CWRU multi-task runs and compute B-file metrics."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch

from dl.data_loader import get_cwru_multi_dataloaders
from dl.model import build_backbone
from experiments.train import MultiTaskHead


CLASS_ID_TO_NAME = {0: "Normal", 1: "B", 2: "IR", 3: "OR"}


def _resolve_embedding_dim(model_scale: str, embedding_dim: int | None) -> int:
    if embedding_dim is not None:
        return int(embedding_dim)
    if model_scale == "xlarge":
        return 1024
    if model_scale == "large":
        return 768
    return 512


def _resolve_base_dir(run_root: Path, base_dir: str) -> Path:
    raw = Path(base_dir)
    if raw.is_absolute() and raw.exists():
        return raw
    candidate = (run_root / raw).resolve()
    if candidate.exists():
        return candidate
    fallback = (run_root / "datasets" / "cwru" / "cwru_processed").resolve()
    if fallback.exists():
        return fallback
    return candidate


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    tp = int(np.logical_and(y_true == 1, y_pred == 1).sum())
    fp = int(np.logical_and(y_true == 0, y_pred == 1).sum())
    fn = int(np.logical_and(y_true == 1, y_pred == 0).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _parse_run_name(run_name: str) -> Tuple[str, int]:
    # format: 20260311_loco_full_<cfg>_s<seed>_e<epochs>
    parts = run_name.split("_")
    cfg = "_".join(parts[3:-2])
    seed = int(parts[-2].replace("s", ""))
    return cfg, seed


def _load_overall_metrics(run_dir: Path) -> Dict[str, float]:
    path = run_dir / "outputs" / "overall_metrics.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out: Dict[str, float] = {}
    for row in df.itertuples(index=False):
        key = str(row.metric)
        val = row.value
        try:
            out[key] = float(val)
        except Exception:
            continue
    return out


def _build_test_loader(cfg: Dict, run_root: Path, num_workers: int):
    base_dir = _resolve_base_dir(run_root=run_root, base_dir=str(cfg.get("base_dir", "cwru_processed")))
    train_loader, val_loader, test_loader = get_cwru_multi_dataloaders(
        batch_size=int(cfg.get("batch_size", 128)),
        split_ratio=tuple(cfg.get("split_ratio", [0.7, 0.15, 0.15])),
        base_dir=str(base_dir),
        split_mode=str(cfg.get("split_mode", "leave_one_condition_out")),
        test_condition_id=cfg.get("test_condition_id"),
        val_condition_id=cfg.get("val_condition_id"),
        risk_semantics=str(cfg.get("risk_semantics", "unified_binary")),
        num_workers=int(num_workers),
        seed=int(cfg.get("seed", 42)),
        fault_subgroup_balance=bool(cfg.get("fault_subgroup_balance", False)),
        fault_agg_mode=str(cfg.get("fault_agg_mode", "window")),
        fault_agg_chunk_size=int(cfg.get("fault_agg_chunk_size", 8)),
        cwru_input_mode=str(cfg.get("cwru_input_mode", "raw_harmonic")),
        cwru_harmonic_orders=tuple(int(x) for x in cfg.get("cwru_harmonic_orders", [1, 2, 3])),
        cwru_harmonic_bandwidth_hz=float(cfg.get("cwru_harmonic_bandwidth_hz", 5.0)),
    )
    return train_loader, val_loader, test_loader


def _evaluate_run(run_dir: Path, run_root: Path, device: torch.device, num_workers: int) -> Tuple[pd.DataFrame, Dict[str, float]]:
    cfg_path = run_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    train_loader, _val_loader, test_loader = _build_test_loader(cfg=cfg, run_root=run_root, num_workers=num_workers)

    embedding_dim = _resolve_embedding_dim(
        model_scale=str(cfg.get("model_scale", "base")),
        embedding_dim=cfg.get("embedding_dim", None),
    )
    condition_vocab = getattr(train_loader.dataset, "condition_vocab", None) or ["unknown"]
    n_condition_classes = int(len(condition_vocab))

    backbone = build_backbone(
        in_channels=2,
        embedding_dim=embedding_dim,
        model_scale=str(cfg.get("model_scale", "base")),
    ).to(device)
    head = MultiTaskHead(
        in_features=embedding_dim,
        n_fault_classes=4,
        n_condition_classes=n_condition_classes,
        dropout=float(cfg.get("head_dropout", 0.0)),
    ).to(device)

    backbone_path = run_dir / "checkpoints" / "backbone.pth"
    head_path = run_dir / "checkpoints" / "multi_head.pth"
    backbone.load_state_dict(torch.load(backbone_path, map_location=device))
    head.load_state_dict(torch.load(head_path, map_location=device))
    backbone.eval()
    head.eval()

    window_rows: List[Dict] = []
    with torch.no_grad():
        for xb, targets, metas in test_loader:
            xb = xb.to(device, non_blocking=True)
            logits = head(backbone(xb))["fault"]
            pred_fault = torch.argmax(logits, dim=1).cpu().numpy()
            true_fault = targets["fault"].cpu().numpy()

            for i, meta in enumerate(metas):
                rel = str(meta.get("relative_path", f"sample_{meta.get('sample_id', i)}"))
                window_rows.append(
                    {
                        "relative_path": rel,
                        "condition_id": str(meta.get("condition_id", "unknown")),
                        "fault_diameter": float(meta.get("fault_diameter", 0.0)),
                        "rpm": int(meta.get("rpm", -1)),
                        "true_fault": int(true_fault[i]),
                        "pred_fault": int(pred_fault[i]),
                        "pred_is_B": int(pred_fault[i] == 1),
                    }
                )

    win_df = pd.DataFrame(window_rows)
    if win_df.empty:
        return win_df, {"b_file_precision": 0.0, "b_file_recall": 0.0, "b_file_f1": 0.0, "b_file_support": 0}

    def _majority(xs: Iterable[int]) -> int:
        return int(Counter(int(x) for x in xs).most_common(1)[0][0])

    file_df = (
        win_df.groupby("relative_path", as_index=False)
        .agg(
            condition_id=("condition_id", "first"),
            fault_diameter=("fault_diameter", "first"),
            rpm=("rpm", "first"),
            n_windows=("true_fault", "size"),
            true_fault=("true_fault", _majority),
            pred_fault_majority=("pred_fault", _majority),
            pred_B_window_ratio=("pred_is_B", "mean"),
        )
        .sort_values("relative_path")
        .reset_index(drop=True)
    )
    file_df["true_name"] = file_df["true_fault"].map(CLASS_ID_TO_NAME)
    file_df["pred_name"] = file_df["pred_fault_majority"].map(CLASS_ID_TO_NAME)
    file_df["is_B_file"] = (file_df["true_fault"] == 1).astype(int)
    file_df["pred_is_B_file"] = (file_df["pred_fault_majority"] == 1).astype(int)
    file_df["is_B_file_correct"] = ((file_df["true_fault"] == 1) & (file_df["pred_fault_majority"] == 1)).astype(int)

    y_true = file_df["is_B_file"].to_numpy()
    y_pred = file_df["pred_is_B_file"].to_numpy()
    p, r, f1 = _binary_prf(y_true=y_true, y_pred=y_pred)
    metrics = {
        "b_file_precision": float(p),
        "b_file_recall": float(r),
        "b_file_f1": float(f1),
        "b_file_support": int((file_df["is_B_file"] == 1).sum()),
    }
    return file_df, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-seed summary with B-file analysis.")
    parser.add_argument("--runs_root", type=str, default="experiments/runs")
    parser.add_argument("--pattern", type=str, default="20260311_loco_full_*_s*_e30")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="experiments/runs/20260311_loco_full")
    args = parser.parse_args()

    run_root = Path.cwd().resolve()
    runs_root = (run_root / args.runs_root).resolve()
    out_dir = (run_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    run_dirs = sorted(p for p in runs_root.glob(args.pattern) if p.is_dir())
    if not run_dirs:
        raise SystemExit(f"no runs found: root={runs_root}, pattern={args.pattern}")

    aggregate_rows: List[Dict] = []
    all_file_rows: List[Dict] = []

    for run_dir in run_dirs:
        run_name = run_dir.name
        cfg, seed = _parse_run_name(run_name)
        overall = _load_overall_metrics(run_dir)
        file_df, b_file_metrics = _evaluate_run(
            run_dir=run_dir, run_root=run_root, device=device, num_workers=args.num_workers
        )
        if file_df.empty:
            continue

        file_df.insert(0, "run_name", run_name)
        file_df.insert(1, "cfg", cfg)
        file_df.insert(2, "seed", seed)
        all_file_rows.append(file_df)

        aggregate_rows.append(
            {
                "run_name": run_name,
                "cfg": cfg,
                "seed": seed,
                "risk_auc": float(overall.get("risk_auc", np.nan)),
                "fault_macro_f1": float(overall.get("fault_macro_f1", np.nan)),
                "fault_acc": float(overall.get("fault_acc", np.nan)),
                "b_file_f1": b_file_metrics["b_file_f1"],
                "b_file_recall": b_file_metrics["b_file_recall"],
                "b_file_precision": b_file_metrics["b_file_precision"],
                "b_file_support": b_file_metrics["b_file_support"],
            }
        )

    per_run_df = pd.DataFrame(aggregate_rows).sort_values(["cfg", "seed"]).reset_index(drop=True)
    all_files_df = pd.concat(all_file_rows, axis=0).reset_index(drop=True)

    b_files_df = all_files_df[all_files_df["is_B_file"] == 1].copy()
    hard_b_df = b_files_df[b_files_df["pred_fault_majority"] != 1].copy()

    summary_df = (
        per_run_df.groupby("cfg", as_index=False)
        .agg(
            seeds=("seed", "count"),
            fault_macro_f1_mean=("fault_macro_f1", "mean"),
            fault_macro_f1_std=("fault_macro_f1", "std"),
            fault_acc_mean=("fault_acc", "mean"),
            fault_acc_std=("fault_acc", "std"),
            risk_auc_mean=("risk_auc", "mean"),
            risk_auc_std=("risk_auc", "std"),
            b_file_f1_mean=("b_file_f1", "mean"),
            b_file_f1_std=("b_file_f1", "std"),
            b_file_recall_mean=("b_file_recall", "mean"),
            b_file_recall_std=("b_file_recall", "std"),
            b_file_precision_mean=("b_file_precision", "mean"),
            b_file_precision_std=("b_file_precision", "std"),
        )
        .sort_values("fault_macro_f1_mean", ascending=False)
        .reset_index(drop=True)
    )

    hard_by_file = (
        hard_b_df.groupby(["relative_path", "fault_diameter"], as_index=False)
        .agg(
            miss_count=("run_name", "count"),
            total_runs=("run_name", "size"),
            miss_runs=("run_name", lambda x: "|".join(sorted(str(v) for v in x))),
            pred_labels=("pred_name", lambda x: "|".join(sorted(str(v) for v in x))),
        )
        .sort_values(["miss_count", "relative_path"], ascending=[False, True])
        .reset_index(drop=True)
    )

    per_run_path = out_dir / "multi_seed_b_file_per_run.csv"
    summary_path = out_dir / "multi_seed_b_file_summary.csv"
    all_files_path = out_dir / "multi_seed_b_file_all_files.csv"
    hard_path = out_dir / "multi_seed_b_hard_files.csv"

    per_run_df.to_csv(per_run_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    all_files_df.to_csv(all_files_path, index=False)
    hard_by_file.to_csv(hard_path, index=False)

    if summary_df.empty:
        best_cfg = "N/A"
    else:
        best_cfg = str(summary_df.iloc[0]["cfg"])

    report_lines: List[str] = []
    report_lines.append("# CWRU Multi Full Data 3x3 Report")
    report_lines.append("")
    report_lines.append("- Split: LOCO with fixed `test_condition_id=load3_rpm1730`, `val_condition_id=load2_rpm1750`.")
    report_lines.append("- Seeds: 42, 43, 44.")
    report_lines.append("- B-file metric definition: file-level majority fault prediction; B is class id 1.")
    report_lines.append("")
    report_lines.append("## Mean ± Std by config")
    for row in summary_df.itertuples(index=False):
        f1_std = 0.0 if pd.isna(row.fault_macro_f1_std) else float(row.fault_macro_f1_std)
        b_std = 0.0 if pd.isna(row.b_file_f1_std) else float(row.b_file_f1_std)
        report_lines.append(
            f"- {row.cfg}: fault_macro_f1={row.fault_macro_f1_mean:.4f}±{f1_std:.4f}, "
            f"b_file_f1={row.b_file_f1_mean:.4f}±{b_std:.4f}, risk_auc={row.risk_auc_mean:.4f}"
        )
    report_lines.append("")
    report_lines.append("## Current best candidate")
    report_lines.append(f"- Best config (by mean fault_macro_f1): `{best_cfg}`.")
    report_lines.append("")
    report_lines.append("## Output files")
    report_lines.append(f"- {per_run_path}")
    report_lines.append(f"- {summary_path}")
    report_lines.append(f"- {all_files_path}")
    report_lines.append(f"- {hard_path}")

    report_path = out_dir / "multi_seed_b_file_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"runs={len(per_run_df)} best={best_cfg}")
    print(f"saved: {report_path}")


if __name__ == "__main__":
    main()
