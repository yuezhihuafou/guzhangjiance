"""
更贴近真实工况的 CWRU 流式验证：

1. 使用训练阶段保存的固定 risk threshold + score direction。
2. 使用同一工况、同一采样率的 healthy file 作为前导段，
   再拼接单个 fault file，构造 pseudo-stream。
3. 在流式序列上做固定阈值 + 连续投票告警，输出告警级指标。

说明：
- CWRU 没有真实连续退化轨迹，本脚本只能构造 healthy->fault 的伪连续流。
- 默认要求 healthy/fault 具有相同 sampling_rate，避免 12k/48k 混拼。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dl.data_loader import get_cwru_multi_dataloaders
from dl.model import build_backbone
from experiments.train import (  # noqa: E402
    CLASS_ID_TO_NAME,
    MultiTaskHead,
    apply_risk_direction,
    evaluate_multi,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CWRU pseudo-stream evaluation for multi-head checkpoints")
    parser.add_argument("--run_dir", type=str, required=True, help="训练 run 目录，包含 checkpoints / outputs / config.json")
    parser.add_argument("--base_dir", type=str, default=None, help="CWRU processed 数据目录；默认读取 run config")
    parser.add_argument("--device", type=str, default="cuda", help="推理设备")
    parser.add_argument("--batch_size", type=int, default=256, help="评估 batch size")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--segment_length", type=int, default=2048, help="分段长度，用于换算秒")
    parser.add_argument("--overlap", type=float, default=0.5, help="分段 overlap，用于换算秒")
    parser.add_argument("--alarm_window", type=int, default=5, help="连续投票窗口长度")
    parser.add_argument("--alarm_votes", type=int, default=3, help="连续投票命中次数")
    parser.add_argument(
        "--require_same_sampling_rate",
        action="store_true",
        default=True,
        help="要求 healthy/fault 采样率一致（默认开启）",
    )
    parser.add_argument(
        "--allow_mixed_sampling_rate",
        action="store_true",
        help="允许 healthy/fault 不同采样率混拼；开启后会覆盖 --require_same_sampling_rate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录；默认写到 <run_dir>/stream_eval",
    )
    return parser.parse_args()


def save_metrics_csv(path: Path, rows: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in rows.items():
            if isinstance(value, (dict, list)):
                writer.writerow([key, json.dumps(value, ensure_ascii=False)])
            else:
                writer.writerow([key, value])


def save_dict_rows_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["empty"])
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            norm_row = {}
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, (dict, list)):
                    norm_row[key] = json.dumps(value, ensure_ascii=False)
                else:
                    norm_row[key] = value
            writer.writerow(norm_row)


def trailing_vote_alarm(raw_alarm: np.ndarray, window: int, votes: int) -> np.ndarray:
    flags = np.asarray(raw_alarm).reshape(-1).astype(np.int64)
    if flags.size == 0:
        return np.zeros((0,), dtype=bool)
    if window <= 1 or votes <= 1:
        return flags.astype(bool)
    window = max(1, int(window))
    votes = max(1, min(int(votes), window))
    padded = np.pad(flags, (window - 1, 0), mode="constant", constant_values=0)
    kernel = np.ones(window, dtype=np.int64)
    sums = np.convolve(padded, kernel, mode="valid")
    return sums >= votes


def majority_vote(values: Iterable[int]) -> Optional[int]:
    vals = list(values)
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def load_run_config(run_dir: Path) -> Dict[str, Any]:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"缺少 config.json: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def cfg_value(config: Dict[str, Any], key: str, default: Any) -> Any:
    value = config.get(key, default)
    return default if value is None else value


def resolve_base_dir(run_dir: Path, args: argparse.Namespace, config: Dict[str, Any]) -> Path:
    if args.base_dir:
        return Path(args.base_dir).expanduser().resolve()
    cfg_base = config.get("base_dir", "datasets/cwru/cwru_processed")
    cfg_base_path = Path(cfg_base)
    if cfg_base_path.is_absolute():
        return cfg_base_path
    return (ROOT_DIR / cfg_base_path).resolve()


def load_threshold_and_direction(run_dir: Path, config: Dict[str, Any]) -> Tuple[float, str]:
    outputs_dir = run_dir / "outputs"
    threshold = float(cfg_value(config, "risk_threshold", 0.5))
    direction = str(cfg_value(config, "risk_score_direction", "normal")).lower()
    th_path = outputs_dir / "risk_threshold.txt"
    dir_path = outputs_dir / "risk_score_direction.txt"
    if th_path.exists():
        threshold = float(th_path.read_text(encoding="utf-8").strip())
    if dir_path.exists():
        direction = dir_path.read_text(encoding="utf-8").strip().lower()
    if direction not in ("normal", "inverted"):
        direction = "normal"
    return threshold, direction


def build_test_loader(
    config: Dict[str, Any],
    base_dir: Path,
    batch_size: int,
    workers: int,
) -> Tuple[Any, Any, Any]:
    split_ratio = tuple(cfg_value(config, "split_ratio", [0.7, 0.15, 0.15]))
    return get_cwru_multi_dataloaders(
        batch_size=batch_size,
        split_ratio=split_ratio,
        base_dir=str(base_dir),
        split_mode=str(cfg_value(config, "split_mode", "random")),
        test_condition_id=config.get("test_condition_id"),
        risk_semantics=str(cfg_value(config, "risk_semantics", "unified_binary")),
        seed=int(cfg_value(config, "seed", 42)),
        num_workers=workers,
        shuffle=True,
    )


def build_model(config: Dict[str, Any], condition_vocab: List[str], device: torch.device) -> Tuple[nn.Module, nn.Module]:
    model_scale = str(cfg_value(config, "model_scale", "small"))
    embedding_dim_cfg = config.get("embedding_dim", None)
    if embedding_dim_cfg is not None:
        embedding_dim = int(embedding_dim_cfg)
    elif model_scale == "xlarge":
        embedding_dim = 1024
    elif model_scale == "large":
        embedding_dim = 768
    else:
        embedding_dim = 512
    head_dropout = float(cfg_value(config, "head_dropout", 0.0))
    backbone = build_backbone(
        in_channels=2,
        embedding_dim=embedding_dim,
        model_scale=model_scale,
    ).to(device)
    head = MultiTaskHead(
        in_features=embedding_dim,
        n_fault_classes=4,
        n_condition_classes=max(1, len(condition_vocab)),
        dropout=head_dropout,
    ).to(device)
    return backbone, head


def load_checkpoint(run_dir: Path, backbone: nn.Module, head: nn.Module, device: torch.device) -> None:
    ckpt_dir = run_dir / "checkpoints"
    backbone_path = ckpt_dir / "backbone.pth"
    head_path = ckpt_dir / "multi_head.pth"
    if not backbone_path.exists():
        raise FileNotFoundError(f"缺少 checkpoint: {backbone_path}")
    if not head_path.exists():
        raise FileNotFoundError(f"缺少 checkpoint: {head_path}")
    backbone.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True))
    head.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True))
    backbone.to(device)
    head.to(device)


def infer_test_predictions(
    run_dir: Path,
    config: Dict[str, Any],
    test_loader: Any,
    condition_vocab: List[str],
    device: torch.device,
    risk_threshold: float,
) -> Dict[str, Any]:
    backbone, head = build_model(config=config, condition_vocab=condition_vocab, device=device)
    load_checkpoint(run_dir=run_dir, backbone=backbone, head=head, device=device)
    loss_fns = {
        "risk": nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([1.0], dtype=torch.float32, device=device)),
        "fault": nn.CrossEntropyLoss(),
        "condition": nn.CrossEntropyLoss(),
    }
    loss_weights = {
        "risk": float(cfg_value(config, "loss_w_risk", 1.0)),
        "fault": float(cfg_value(config, "loss_w_fault", 1.0)),
        "condition": float(cfg_value(config, "loss_w_condition", 0.5)),
    }
    return evaluate_multi(
        backbone=backbone,
        head=head,
        loss_fns=loss_fns,
        loss_weights=loss_weights,
        dataloader=test_loader,
        device=device,
        risk_threshold=risk_threshold,
    )


def attach_raw_metadata(
    eval_out: Dict[str, Any],
    metadata: List[Dict[str, Any]],
    risk_direction: str,
    risk_threshold: float,
) -> List[Dict[str, Any]]:
    risk_scores = apply_risk_direction(eval_out["risk_probs"], risk_direction)
    fault_pred = np.argmax(eval_out["fault_logits"], axis=1).astype(np.int64)
    condition_pred = np.argmax(eval_out["condition_logits"], axis=1).astype(np.int64)
    rows: List[Dict[str, Any]] = []
    for i, meta in enumerate(eval_out["meta"]):
        sample_id = int(meta["sample_id"])
        raw_meta = dict(metadata[sample_id])
        raw_meta["sample_id"] = sample_id
        raw_meta["condition_id"] = str(meta.get("condition_id", "unknown"))
        raw_meta["risk_score"] = float(risk_scores[i])
        raw_meta["risk_target"] = int(float(eval_out["risk_targets"][i]))
        raw_meta["fault_target"] = int(eval_out["fault_targets"][i])
        raw_meta["fault_pred"] = int(fault_pred[i])
        raw_meta["condition_pred"] = int(condition_pred[i])
        raw_meta["risk_alarm_raw"] = int(risk_scores[i] >= risk_threshold)
        rows.append(raw_meta)
    return rows


def build_streams(
    sample_rows: List[Dict[str, Any]],
    require_same_sampling_rate: bool,
) -> Tuple[List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]], Dict[str, Any]]:
    by_file: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        condition_id = f"load{int(row['load_hp'])}_rpm{int(row['rpm'])}"
        sampling_rate = int(row["sampling_rate"])
        relative_path = str(row["relative_path"])
        by_file[(condition_id, sampling_rate, relative_path)].append(row)

    for rows in by_file.values():
        rows.sort(key=lambda x: int(x["sample_id"]))

    normal_files: Dict[Tuple[str, int], List[List[Dict[str, Any]]]] = defaultdict(list)
    fault_files: List[Tuple[List[Dict[str, Any]], Dict[str, Any]]] = []
    sampling_stats = Counter()
    for (condition_id, sampling_rate, relative_path), rows in by_file.items():
        if not rows:
            continue
        fault_label = int(rows[0]["fault_label"])
        sampling_stats[(condition_id, sampling_rate, fault_label)] += 1
        if fault_label == 0:
            normal_files[(condition_id, sampling_rate)].append(rows)
        else:
            fault_files.append((rows, {"condition_id": condition_id, "sampling_rate": sampling_rate, "relative_path": relative_path}))

    streams: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    skipped_no_normal: List[Dict[str, Any]] = []
    for fault_rows, info in fault_files:
        condition_id = str(info["condition_id"])
        sampling_rate = int(info["sampling_rate"])
        normal_key = (condition_id, sampling_rate)
        normal_candidates = normal_files.get(normal_key, [])
        if not normal_candidates and not require_same_sampling_rate:
            normal_candidates = normal_files.get((condition_id, 12000), [])
        if not normal_candidates:
            skipped_no_normal.append(
                {
                    "condition_id": condition_id,
                    "sampling_rate": sampling_rate,
                    "fault_file": str(info["relative_path"]),
                    "fault_label": int(fault_rows[0]["fault_label"]),
                }
            )
            continue
        streams.append((normal_candidates[0], fault_rows))

    debug = {
        "n_unique_files": len(by_file),
        "n_fault_files": len(fault_files),
        "n_normal_files": sum(len(v) for v in normal_files.values()),
        "skipped_no_normal": skipped_no_normal,
        "sampling_file_counts": {
            f"{cond}|{sr}|fault{fl}": count for (cond, sr, fl), count in sorted(sampling_stats.items())
        },
    }
    return streams, debug


def evaluate_streams(
    streams: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    alarm_window: int,
    alarm_votes: int,
    segment_length: int,
    overlap: float,
    risk_threshold: float,
    risk_direction: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    hop_length = max(1, int(round(float(segment_length) * (1.0 - float(overlap)))))
    stream_rows: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []

    for idx, (normal_rows, fault_rows) in enumerate(streams):
        normal_rows = sorted(normal_rows, key=lambda x: int(x["sample_id"]))
        fault_rows = sorted(fault_rows, key=lambda x: int(x["sample_id"]))
        seq = normal_rows + fault_rows
        onset = len(normal_rows)
        risk_scores = np.array([float(r["risk_score"]) for r in seq], dtype=np.float64)
        raw_alarm = np.array([int(r["risk_alarm_raw"]) for r in seq], dtype=np.int64)
        smooth_alarm = trailing_vote_alarm(raw_alarm, window=alarm_window, votes=alarm_votes)
        fault_preds = [int(r["fault_pred"]) for r in seq]
        fault_label = int(fault_rows[0]["fault_label"])
        sampling_rate = int(fault_rows[0]["sampling_rate"])
        delay_idx = None
        post_alarm = smooth_alarm[onset:]
        if post_alarm.any():
            delay_idx = int(np.argmax(post_alarm))
        delay_sec = None if delay_idx is None else float(delay_idx * hop_length / max(1, sampling_rate))
        post_onset_majority = majority_vote(fault_preds[onset:])
        post_alarm_majority = majority_vote(fault_preds[onset + delay_idx :]) if delay_idx is not None else None
        pre_alarm = smooth_alarm[:onset]

        stream_id = f"stream_{idx:03d}"
        stream_rows.append(
            {
                "stream_id": stream_id,
                "condition_id": f"load{int(fault_rows[0]['load_hp'])}_rpm{int(fault_rows[0]['rpm'])}",
                "sampling_rate": sampling_rate,
                "normal_file": str(normal_rows[0]["relative_path"]),
                "fault_file": str(fault_rows[0]["relative_path"]),
                "fault_label": fault_label,
                "fault_name": CLASS_ID_TO_NAME.get(fault_label, str(fault_label)),
                "n_normal_windows": len(normal_rows),
                "n_fault_windows": len(fault_rows),
                "risk_threshold": risk_threshold,
                "risk_direction": risk_direction,
                "alarm_window": alarm_window,
                "alarm_votes": alarm_votes,
                "pre_fault_alarm_count": int(pre_alarm.sum()),
                "pre_fault_alarm_rate": float(pre_alarm.mean()) if pre_alarm.size > 0 else 0.0,
                "had_false_alarm": int(pre_alarm.any()),
                "detected": int(post_alarm.any()),
                "detection_delay_windows": "" if delay_idx is None else int(delay_idx),
                "detection_delay_sec": "" if delay_sec is None else delay_sec,
                "post_fault_alarm_coverage": float(post_alarm.mean()) if post_alarm.size > 0 else 0.0,
                "risk_mean_normal": float(risk_scores[:onset].mean()) if onset > 0 else 0.0,
                "risk_mean_fault": float(risk_scores[onset:].mean()) if onset < risk_scores.size else 0.0,
                "fault_majority_post_onset": "" if post_onset_majority is None else int(post_onset_majority),
                "fault_majority_post_onset_name": "" if post_onset_majority is None else CLASS_ID_TO_NAME.get(post_onset_majority, str(post_onset_majority)),
                "fault_majority_post_onset_acc": 0 if post_onset_majority is None else int(post_onset_majority == fault_label),
                "fault_majority_post_alarm": "" if post_alarm_majority is None else int(post_alarm_majority),
                "fault_majority_post_alarm_name": "" if post_alarm_majority is None else CLASS_ID_TO_NAME.get(post_alarm_majority, str(post_alarm_majority)),
                "fault_majority_post_alarm_acc": 0 if post_alarm_majority is None else int(post_alarm_majority == fault_label),
            }
        )

        for t, row in enumerate(seq):
            trace_rows.append(
                {
                    "stream_id": stream_id,
                    "t": t,
                    "phase": "normal" if t < onset else "fault",
                    "sample_id": int(row["sample_id"]),
                    "relative_path": str(row["relative_path"]),
                    "fault_label": int(row["fault_label"]),
                    "fault_pred": int(row["fault_pred"]),
                    "risk_score": float(row["risk_score"]),
                    "risk_alarm_raw": int(raw_alarm[t]),
                    "risk_alarm_smooth": int(smooth_alarm[t]),
                }
            )

    detected_delays = [float(r["detection_delay_windows"]) for r in stream_rows if r["detection_delay_windows"] != ""]
    detected_delays_sec = [float(r["detection_delay_sec"]) for r in stream_rows if r["detection_delay_sec"] != ""]
    overall = {
        "n_streams": len(stream_rows),
        "detection_rate": float(np.mean([r["detected"] for r in stream_rows])) if stream_rows else 0.0,
        "false_alarm_stream_rate": float(np.mean([r["had_false_alarm"] for r in stream_rows])) if stream_rows else 0.0,
        "mean_pre_fault_alarm_rate": float(np.mean([r["pre_fault_alarm_rate"] for r in stream_rows])) if stream_rows else 0.0,
        "median_detection_delay_windows": float(np.median(detected_delays)) if detected_delays else "",
        "median_detection_delay_sec": float(np.median(detected_delays_sec)) if detected_delays_sec else "",
        "mean_post_fault_alarm_coverage": float(np.mean([r["post_fault_alarm_coverage"] for r in stream_rows])) if stream_rows else 0.0,
        "fault_majority_acc_post_onset": float(np.mean([r["fault_majority_post_onset_acc"] for r in stream_rows])) if stream_rows else 0.0,
        "fault_majority_acc_post_alarm": float(np.mean([r["fault_majority_post_alarm_acc"] for r in stream_rows])) if stream_rows else 0.0,
        "alarm_window": alarm_window,
        "alarm_votes": alarm_votes,
        "segment_length": segment_length,
        "overlap": overlap,
        "hop_length": hop_length,
        "risk_threshold": risk_threshold,
        "risk_direction": risk_direction,
    }
    return stream_rows, overall, trace_rows


def build_fault_summary(stream_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_fault: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in stream_rows:
        by_fault[int(row["fault_label"])].append(row)
    summary_rows: List[Dict[str, Any]] = []
    for fault_label, rows in sorted(by_fault.items()):
        delays = [float(r["detection_delay_sec"]) for r in rows if r["detection_delay_sec"] != ""]
        summary_rows.append(
            {
                "fault_label": fault_label,
                "fault_name": CLASS_ID_TO_NAME.get(fault_label, str(fault_label)),
                "n_streams": len(rows),
                "detection_rate": float(np.mean([r["detected"] for r in rows])),
                "false_alarm_stream_rate": float(np.mean([r["had_false_alarm"] for r in rows])),
                "mean_pre_fault_alarm_rate": float(np.mean([r["pre_fault_alarm_rate"] for r in rows])),
                "median_detection_delay_sec": float(np.median(delays)) if delays else "",
                "mean_post_fault_alarm_coverage": float(np.mean([r["post_fault_alarm_coverage"] for r in rows])),
                "fault_majority_acc_post_onset": float(np.mean([r["fault_majority_post_onset_acc"] for r in rows])),
                "fault_majority_acc_post_alarm": float(np.mean([r["fault_majority_post_alarm_acc"] for r in rows])),
            }
        )
    return summary_rows


def write_markdown_summary(
    output_dir: Path,
    run_dir: Path,
    config: Dict[str, Any],
    debug: Dict[str, Any],
    overall: Dict[str, Any],
    fault_summary: List[Dict[str, Any]],
) -> None:
    md_path = output_dir / "stream_summary.md"
    lines: List[str] = []
    lines.append("# CWRU Streaming Validation Summary")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- run_dir: `{run_dir}`")
    lines.append(f"- split_mode: `{config.get('split_mode', 'random')}`")
    lines.append(f"- seed: `{config.get('seed', 42)}`")
    lines.append(f"- alarm_window / votes: `{overall['alarm_window']}` / `{overall['alarm_votes']}`")
    lines.append(f"- risk_threshold / direction: `{overall['risk_threshold']}` / `{overall['risk_direction']}`")
    lines.append("")
    lines.append("## Overall")
    lines.append(f"- n_streams: `{overall['n_streams']}`")
    lines.append(f"- detection_rate: `{overall['detection_rate']:.6f}`")
    lines.append(f"- false_alarm_stream_rate: `{overall['false_alarm_stream_rate']:.6f}`")
    lines.append(f"- mean_pre_fault_alarm_rate: `{overall['mean_pre_fault_alarm_rate']:.6f}`")
    lines.append(f"- median_detection_delay_sec: `{overall['median_detection_delay_sec']}`")
    lines.append(f"- mean_post_fault_alarm_coverage: `{overall['mean_post_fault_alarm_coverage']:.6f}`")
    lines.append(f"- fault_majority_acc_post_onset: `{overall['fault_majority_acc_post_onset']:.6f}`")
    lines.append(f"- fault_majority_acc_post_alarm: `{overall['fault_majority_acc_post_alarm']:.6f}`")
    lines.append("")
    lines.append("## Coverage")
    lines.append(f"- n_fault_files: `{debug['n_fault_files']}`")
    lines.append(f"- n_normal_files: `{debug['n_normal_files']}`")
    lines.append(f"- skipped_no_normal: `{len(debug['skipped_no_normal'])}`")
    lines.append("")
    if fault_summary:
        lines.append("## By Fault Type")
        lines.append("")
        lines.append("| fault | n_streams | detection_rate | pre_alarm_rate | median_delay_sec | post_alarm_coverage | fault_acc_post_alarm |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in fault_summary:
            lines.append(
                "| {fault_name} | {n_streams} | {detection_rate:.6f} | {mean_pre_fault_alarm_rate:.6f} | {median_detection_delay_sec} | {mean_post_fault_alarm_coverage:.6f} | {fault_majority_acc_post_alarm:.6f} |".format(
                    **row
                )
            )
        lines.append("")
    lines.append("## Notes")
    lines.append("- This protocol is pseudo-streaming: same-condition healthy prefix + single fault file.")
    lines.append("- CWRU does not provide real degradation onset, so the transition point is synthetic.")
    lines.append("- When healthy and fault sampling rates cannot match, the stream is skipped by default.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.allow_mixed_sampling_rate:
        args.require_same_sampling_rate = False

    run_dir = Path(args.run_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (run_dir / "stream_eval")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_run_config(run_dir=run_dir)
    if str(config.get("task")) != "multi":
        raise ValueError(f"仅支持 multi run，当前 task={config.get('task')}")
    if str(config.get("data_source")) != "cwru":
        raise ValueError(f"仅支持 CWRU run，当前 data_source={config.get('data_source')}")

    base_dir = resolve_base_dir(run_dir=run_dir, args=args, config=config)
    metadata_path = base_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"缺少 metadata.json: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    threshold, direction = load_threshold_and_direction(run_dir=run_dir, config=config)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    _, _, test_loader = build_test_loader(
        config=config,
        base_dir=base_dir,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    condition_vocab = getattr(test_loader.dataset, "condition_vocab", None) or ["unknown"]
    eval_out = infer_test_predictions(
        run_dir=run_dir,
        config=config,
        test_loader=test_loader,
        condition_vocab=condition_vocab,
        device=device,
        risk_threshold=threshold,
    )
    sample_rows = attach_raw_metadata(
        eval_out=eval_out,
        metadata=metadata,
        risk_direction=direction,
        risk_threshold=threshold,
    )
    streams, debug = build_streams(
        sample_rows=sample_rows,
        require_same_sampling_rate=args.require_same_sampling_rate,
    )
    stream_rows, overall, trace_rows = evaluate_streams(
        streams=streams,
        alarm_window=args.alarm_window,
        alarm_votes=args.alarm_votes,
        segment_length=args.segment_length,
        overlap=args.overlap,
        risk_threshold=threshold,
        risk_direction=direction,
    )
    overall["split_mode"] = config.get("split_mode", "random")
    overall["seed"] = int(cfg_value(config, "seed", 42))
    overall["require_same_sampling_rate"] = int(args.require_same_sampling_rate)
    overall["n_fault_files_total"] = int(debug["n_fault_files"])
    overall["n_skipped_no_normal"] = int(len(debug["skipped_no_normal"]))
    fault_summary = build_fault_summary(stream_rows)

    save_metrics_csv(output_dir / "stream_overall_metrics.csv", overall)
    save_dict_rows_csv(output_dir / "stream_per_file_metrics.csv", stream_rows)
    save_dict_rows_csv(output_dir / "stream_fault_summary.csv", fault_summary)
    save_dict_rows_csv(output_dir / "stream_trace.csv", trace_rows)
    save_dict_rows_csv(output_dir / "stream_skipped.csv", debug["skipped_no_normal"])
    (output_dir / "stream_debug.json").write_text(json.dumps(debug, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_summary(
        output_dir=output_dir,
        run_dir=run_dir,
        config=config,
        debug=debug,
        overall=overall,
        fault_summary=fault_summary,
    )

    print(f"run_dir={run_dir}")
    print(f"output_dir={output_dir}")
    print(f"n_streams={overall['n_streams']}")
    print(f"detection_rate={overall['detection_rate']:.6f}")
    print(f"false_alarm_stream_rate={overall['false_alarm_stream_rate']:.6f}")
    print(f"fault_majority_acc_post_alarm={overall['fault_majority_acc_post_alarm']:.6f}")


if __name__ == "__main__":
    main()
