"""
Build NPZ cache files from sound API JSON/XLSX outputs.

The converter prefers JSON outputs that include metadata and falls back to XLSX
when a same-stem JSON file is unavailable.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from core.json_io import loadFirstJson


DataBundle = Dict[str, object]
Task = Dict[str, object]


def _load_pandas_if_needed():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to read XLSX fallback files") from exc
    return pd


def _load_openpyxl_if_needed():
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError("openpyxl is required to inspect XLSX files") from exc
    return load_workbook


def parse_bearing_id_from_filename(filename: str) -> Optional[str]:
    stem = Path(filename).stem
    match = re.match(r"XJTU-SY_(.+?)(?:_t?\d+)?$", stem)
    if match:
        return match.group(1)

    match = re.match(r"(.+?)(?:_t?\d+)?$", stem)
    if not match:
        return None

    bearing_id = match.group(1)
    if bearing_id.endswith("_wav"):
        bearing_id = bearing_id[:-4]
    return bearing_id or None


def parse_t_from_filename(filename: str) -> Optional[int]:
    stem = Path(filename).stem
    for pattern in (r"_t(\d+)$", r"_(\d{6})$"):
        match = re.search(pattern, stem)
        if match:
            return int(match.group(1))
    return None


def _load_json_with_metadata(json_path: str) -> Tuple[Optional[dict], dict]:
    try:
        payload = loadFirstJson(json_path)
    except Exception:
        return None, {}

    if not isinstance(payload, dict):
        return None, {}

    if isinstance(payload.get("data"), dict):
        data_dict = payload["data"]
        metadata = payload.get("metadata", {}) or {}
    else:
        data_dict = payload
        metadata = payload.get("metadata", {}) or {}

    return data_dict, metadata if isinstance(metadata, dict) else {}


def parse_bearing_id_from_json_metadata(json_path: str) -> Optional[str]:
    _, metadata = _load_json_with_metadata(json_path)
    bearing_id = metadata.get("bearing_id")
    return str(bearing_id) if bearing_id not in (None, "") else None


def parse_t_from_json_metadata(json_path: str) -> Optional[int]:
    _, metadata = _load_json_with_metadata(json_path)
    value = metadata.get("t")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_bearing_id_from_xlsx_first_row(xlsx_path: str) -> Optional[str]:
    try:
        load_workbook = _load_openpyxl_if_needed()
        workbook = load_workbook(xlsx_path, read_only=True, data_only=True)
        try:
            worksheet = workbook.active
            text = worksheet.cell(row=1, column=1).value
            if not text:
                return None
            match = re.search(r"XJTU-SY_(.+)", str(text))
            return match.group(1) if match else None
        finally:
            workbook.close()
    except Exception:
        return None


def load_data_from_json(json_path: str) -> Optional[DataBundle]:
    data_dict, metadata = _load_json_with_metadata(json_path)
    if not data_dict:
        return None

    try:
        frequency = np.asarray(data_dict.get("frequency", []), dtype=np.float32)
        volume = np.asarray(data_dict.get("volume", []), dtype=np.float32)
        density = np.asarray(data_dict.get("density", []), dtype=np.float32)
    except Exception:
        return None

    return {
        "frequency": frequency,
        "volume": volume,
        "density": density,
        "metadata": metadata,
    }


def load_data_from_xlsx(xlsx_path: str) -> Optional[DataBundle]:
    try:
        pd = _load_pandas_if_needed()
        frame = pd.read_excel(xlsx_path, header=None, skiprows=2, nrows=3000)
    except Exception:
        return None

    if frame.shape[0] < 3000 or frame.shape[1] < 3:
        return None

    return {
        "frequency": frame.iloc[:, 0].to_numpy(dtype=np.float32),
        "volume": frame.iloc[:, 1].to_numpy(dtype=np.float32),
        "density": frame.iloc[:, 2].to_numpy(dtype=np.float32),
        "metadata": {},
    }


def quality_check(
    frequency: np.ndarray,
    volume: np.ndarray,
    density: np.ndarray,
    min_length: int = 3000,
    min_non_zero_ratio: float = 0.05,
) -> Tuple[bool, str]:
    lengths = (len(frequency), len(volume), len(density))
    if lengths != (min_length, min_length, min_length):
        return False, f"length mismatch: frequency={lengths[0]}, volume={lengths[1]}, density={lengths[2]}, expected={min_length}"

    for name, array in (("frequency", frequency), ("volume", volume), ("density", density)):
        if not np.all(np.isfinite(array)):
            return False, f"{name} contains non-finite values"

    if np.any(volume < 0):
        return False, f"volume contains {int(np.sum(volume < 0))} negative values"

    non_zero_ratio = float(np.sum(volume > 0)) / float(len(volume))
    if non_zero_ratio < min_non_zero_ratio:
        return False, f"volume non-zero ratio too low: {non_zero_ratio:.4f} < {min_non_zero_ratio:.4f}"

    if float(np.std(np.log1p(volume))) < 1e-6:
        return False, "log1p(volume) std is near zero"
    if float(np.std(density)) < 1e-6:
        return False, "density std is near zero"

    return True, ""


def process_single_sample_structured(
    task: Task,
    output_dir: str,
    skip_existing: bool = True,
    min_length: int = 3000,
    min_non_zero_ratio: float = 0.05,
) -> Tuple[bool, str, Optional[str], Optional[int], Optional[int]]:
    source_path = str(task["source_path"])
    source_type = str(task["source_type"])
    bearing_id = str(task["bearing_id"])
    t_value = int(task["t"])
    original_t = task.get("original_t")

    if source_type == "json":
        data = load_data_from_json(source_path)
    elif source_type == "xlsx":
        data = load_data_from_xlsx(source_path)
    else:
        return False, f"unsupported source type: {source_type}", "unsupported_source_type", None, None

    if data is None:
        return False, f"failed to load data: {source_path}", "load_error", None, None

    metadata = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
    raw_label = metadata.get("fault_label", metadata.get("health_label", -1))
    try:
        fault_label = int(raw_label) if raw_label is not None else -1
    except (TypeError, ValueError):
        fault_label = -1

    frequency = np.asarray(data["frequency"], dtype=np.float32)
    volume = np.asarray(data["volume"], dtype=np.float32)
    density = np.asarray(data["density"], dtype=np.float32)

    is_valid, reason = quality_check(frequency, volume, density, min_length=min_length, min_non_zero_ratio=min_non_zero_ratio)
    if not is_valid:
        return False, f"quality check failed: {reason}", f"quality_check_failed: {reason}", None, fault_label

    bearing_dir = Path(output_dir) / bearing_id
    bearing_dir.mkdir(parents=True, exist_ok=True)
    npz_path = bearing_dir / f"{t_value:06d}.npz"

    if skip_existing and npz_path.exists():
        return True, f"skipped existing: {npz_path}", None, t_value, None

    features = np.stack((np.log1p(volume), density), axis=0).astype(np.float32)
    payload = {
        "x": features,
        "frequency": frequency,
        "bearing_id": bearing_id,
        "t": t_value,
        "source_path": source_path,
        "fault_label": fault_label,
    }
    if original_t is not None:
        payload["orig_t"] = int(original_t)

    temp_path = npz_path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(temp_path, **payload)
        temp_path.replace(npz_path)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return False, f"write failed: {exc}", f"write_error: {exc}", None, fault_label

    return True, f"written: {npz_path}", None, t_value, fault_label


def scan_input_files_recursive(json_dir: Optional[str] = None, xlsx_dir: Optional[str] = None) -> List[Dict[str, object]]:
    files: List[Dict[str, object]] = []
    json_stems = set()

    if json_dir and os.path.exists(json_dir):
        for json_file in Path(json_dir).rglob("*.json"):
            files.append({"path": str(json_file), "type": "json", "priority": 1})
            json_stems.add(json_file.stem)

    if xlsx_dir and os.path.exists(xlsx_dir):
        for xlsx_file in Path(xlsx_dir).rglob("*.xlsx"):
            if xlsx_file.stem in json_stems:
                continue
            files.append({"path": str(xlsx_file), "type": "xlsx", "priority": 2})

    return files


def _assign_fill_gap_t(group: List[Task]) -> None:
    existing = sorted(item["t"] for item in group if item["t"] is not None)
    if not existing:
        for index, item in enumerate(group):
            item["t"] = index
        return

    expected_range = set(range(len(group)))
    existing_set = set(int(value) for value in existing)
    if not existing_set.issubset(expected_range):
        for index, item in enumerate(group):
            item["t"] = index
        return

    missing_values = iter(sorted(expected_range - existing_set))
    for item in group:
        if item["t"] is None:
            item["t"] = next(missing_values)


def build_structured_tasks(files: List[Dict[str, object]], t_policy: str = "renumber") -> List[Task]:
    parsed_files: List[Task] = []
    missing_t_initial = 0

    for file_info in tqdm(files, desc="parse bearing_id/t", unit="file"):
        source_path = str(file_info["path"])
        source_type = str(file_info["type"])
        filename = Path(source_path).name

        bearing_id = parse_bearing_id_from_filename(filename)
        t_value = parse_t_from_filename(filename)

        if source_type == "json":
            if bearing_id is None:
                bearing_id = parse_bearing_id_from_json_metadata(source_path)
            if t_value is None:
                t_value = parse_t_from_json_metadata(source_path)
        elif source_type == "xlsx" and bearing_id is None:
            bearing_id = parse_bearing_id_from_xlsx_first_row(source_path)

        if t_value is None:
            missing_t_initial += 1
        if bearing_id is None:
            bearing_id = Path(source_path).stem

        parsed_files.append(
            {
                "source_path": source_path,
                "bearing_id": bearing_id,
                "t": t_value,
                "original_t": t_value,
                "source_type": source_type,
            }
        )

    if missing_t_initial:
        print(f"[parse] {missing_t_initial} files have no explicit original t; applying t_policy={t_policy!r}")

    grouped: Dict[str, List[Task]] = defaultdict(list)
    for item in parsed_files:
        grouped[str(item["bearing_id"])] .append(item)

    tasks: List[Task] = []
    for _, group in grouped.items():
        group.sort(key=lambda item: Path(str(item["source_path"])).name)
        if t_policy == "fill_gaps":
            _assign_fill_gap_t(group)
        else:
            for index, item in enumerate(group):
                item["t"] = index
        tasks.extend(group)

    tasks.sort(key=lambda item: (str(item["bearing_id"]), int(item["t"])))
    return tasks


def check_original_t_quality(tasks: List[Task], threshold: float = 0.3) -> Dict[str, Dict[str, object]]:
    grouped: Dict[str, List[Task]] = defaultdict(list)
    for task in tasks:
        grouped[str(task["bearing_id"])] .append(task)

    warnings: Dict[str, Dict[str, object]] = {}
    for bearing_id, group in grouped.items():
        with_orig = [item for item in group if item.get("original_t") is not None]
        if not with_orig:
            continue

        with_orig.sort(key=lambda item: Path(str(item["source_path"])).name)
        orig_values = [int(item["original_t"]) for item in with_orig]
        issues = {"disorder": 0, "duplicate": 0, "gaps": 0}

        counter = Counter(orig_values)
        issues["duplicate"] = sum(1 for count in counter.values() if count > 1)
        issues["disorder"] = sum(1 for prev, cur in zip(orig_values, orig_values[1:]) if cur <= prev)

        sorted_unique = sorted(set(orig_values))
        if sorted_unique:
            expected = set(range(len(sorted_unique)))
            actual = set(sorted_unique)
            issues["gaps"] = len(expected - actual) + len(actual - expected)

        total_issues = sum(issues.values())
        ratio = total_issues / len(with_orig)
        if ratio >= threshold:
            warnings[bearing_id] = {
                "total_files": len(group),
                "files_with_orig_t": len(with_orig),
                "issues": issues,
                "problem_ratio": ratio,
                "orig_t_values": orig_values[:20],
            }
    return warnings


def verify_t_continuity(output_dir: str) -> Dict[str, List[int]]:
    output_path = Path(output_dir)
    if not output_path.exists():
        return {}

    bad_bearings: Dict[str, List[int]] = {}
    for bearing_dir in output_path.iterdir():
        if not bearing_dir.is_dir():
            continue
        t_values = []
        for npz_file in bearing_dir.glob("*.npz"):
            try:
                t_values.append(int(npz_file.stem))
            except ValueError:
                continue
        if not t_values:
            continue
        t_values.sort()
        expected = list(range(len(t_values)))
        if t_values != expected:
            bad_bearings[bearing_dir.name] = sorted(set(expected) - set(t_values))
    return bad_bearings


def _write_bad_files(path: Path, bad_files: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("cache build bad files\n")
        handle.write("=" * 80 + "\n")
        for item in bad_files:
            handle.write(f"file: {item['path']}\n")
            handle.write(f"bearing_id: {item['bearing_id']}\n")
            handle.write(f"t: {item['t']}\n")
            handle.write(f"reason: {item['reason']}\n")
            handle.write("-" * 80 + "\n")


def _write_orig_t_warnings(path: Path, warnings: Dict[str, Dict[str, object]], threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("orig_t warnings\n")
        handle.write("=" * 80 + "\n")
        handle.write(f"generated_at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.write(f"warning_threshold: {threshold:.2f}\n\n")
        for bearing_id, info in sorted(warnings.items()):
            handle.write(f"bearing_id: {bearing_id}\n")
            handle.write(f"total_files: {info['total_files']}\n")
            handle.write(f"files_with_orig_t: {info['files_with_orig_t']}\n")
            handle.write(f"problem_ratio: {info['problem_ratio']:.4f}\n")
            handle.write(f"issues: {json.dumps(info['issues'], ensure_ascii=False)}\n")
            handle.write(f"orig_t_values_preview: {info['orig_t_values']}\n")
            handle.write("-" * 80 + "\n")


def _write_bad_bearings(path: Path, bad_bearings: Dict[str, List[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("bad bearings\n")
        handle.write("=" * 80 + "\n")
        for bearing_id, missing in sorted(bad_bearings.items()):
            handle.write(f"bearing_id: {bearing_id}\n")
            handle.write(f"missing_t: {missing}\n")
            handle.write("-" * 80 + "\n")


def _write_index(index_path: Path, records: List[Dict[str, object]]) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda item: (str(item["bearing_id"]), int(item["t"]))):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build sound_api cache NPZ files from JSON/XLSX outputs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python build_sound_api_cache.py
  python build_sound_api_cache.py --json_dir datasets/sound_api/output_json --xlsx_dir datasets/sound_api/output_xlsx --output_dir datasets/sound_api/cache_npz --workers 8
  python build_sound_api_cache.py --no-skip-existing
        """,
    )
    parser.add_argument("--json_dir", default="datasets/sound_api/output_json", help="Input JSON directory")
    parser.add_argument("--xlsx_dir", default="datasets/sound_api/output_xlsx", help="Input XLSX fallback directory")
    parser.add_argument("--output_dir", default="datasets/sound_api/cache_npz", help="Output cache directory")
    parser.add_argument("--workers", type=int, default=None, help="Worker count (default: min(32, cpu_count))")
    parser.add_argument("--no-skip-existing", action="store_true", help="Rewrite existing NPZ files instead of skipping them")
    parser.add_argument("--min-length", type=int, default=3000, help="Expected frequency/value sequence length")
    parser.add_argument("--min-non-zero-ratio", type=float, default=0.05, help="Minimum non-zero ratio for volume")
    parser.add_argument("--bad-files", default="datasets/sound_api/logs/bad_files_cache.txt", help="Write bad file report here")
    parser.add_argument("--bad-bearings", default="datasets/sound_api/logs/bad_bearings.txt", help="Write bad bearing report here")
    parser.add_argument("--t-policy", choices=["renumber", "fill_gaps"], default="renumber", help="Assignment policy for t values")
    parser.add_argument("--orig-t-warning-threshold", type=float, default=0.3, help="Warning threshold for original t quality")
    parser.add_argument("--warnings-file", default="datasets/sound_api/logs/warnings.txt", help="Write orig_t warnings here")
    parser.add_argument("--index-file", default=None, help="Write cache index jsonl here (default: {output_dir}/index.jsonl)")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional max number of scanned source files to process")
    args = parser.parse_args()

    print("=" * 80)
    print("Build sound_api cache NPZ")
    print("=" * 80)
    print(f"JSON dir: {args.json_dir}")
    print(f"XLSX dir: {args.xlsx_dir}")

    input_files = scan_input_files_recursive(args.json_dir, args.xlsx_dir)
    if not input_files:
        raise SystemExit("no JSON/XLSX input files found")

    if args.max_samples and args.max_samples > 0:
        input_files = input_files[: args.max_samples]
        print(f"Limiting to first {len(input_files)} files")

    print(f"Found {len(input_files)} input files")
    tasks = build_structured_tasks(input_files, t_policy=args.t_policy)
    print(f"Built {len(tasks)} tasks")

    if args.t_policy == "renumber":
        warnings = check_original_t_quality(tasks, threshold=args.orig_t_warning_threshold)
        if warnings:
            _write_orig_t_warnings(Path(args.warnings_file), warnings, args.orig_t_warning_threshold)
            print(f"[WARN] {len(warnings)} bearings have orig_t issues -> {args.warnings_file}")
        else:
            print("[OK] original t quality check passed")

    workers = args.workers or min(32, multiprocessing.cpu_count())
    print(f"Workers: {workers}")

    success_count = 0
    skip_count = 0
    fail_count = 0
    bad_files: List[Dict[str, object]] = []
    index_records: List[Dict[str, object]] = []
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                process_single_sample_structured,
                task,
                args.output_dir,
                not args.no_skip_existing,
                args.min_length,
                args.min_non_zero_ratio,
            ): task
            for task in tasks
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="build cache", unit="file"):
            task = futures[future]
            try:
                success, message, bad_reason, actual_t, fault_label = future.result()
            except Exception as exc:
                success = False
                message = str(exc)
                bad_reason = f"exception: {exc}"
                actual_t = None
                fault_label = None

            if success:
                if message.startswith("skipped existing"):
                    skip_count += 1
                else:
                    success_count += 1
                if actual_t is not None:
                    record = {
                        "t": int(actual_t),
                        "orig_t": int(task["original_t"]) if task.get("original_t") is not None else None,
                        "path": Path(str(task["source_path"])).name,
                        "bearing_id": str(task["bearing_id"]),
                    }
                    if fault_label is not None:
                        record["fault_label"] = int(fault_label)
                    index_records.append(record)
            else:
                fail_count += 1
                bad_files.append(
                    {
                        "path": str(task["source_path"]),
                        "bearing_id": str(task["bearing_id"]),
                        "t": task.get("t"),
                        "reason": bad_reason or message,
                    }
                )
                print(f"FAILED: {task['source_path']} -> {message}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("Done")
    print("=" * 80)
    print(f"written: {success_count}")
    print(f"skipped: {skip_count}")
    print(f"failed: {fail_count}")
    print(f"elapsed_sec: {elapsed:.2f}")
    if tasks:
        print(f"throughput_files_per_sec: {len(tasks) / max(elapsed, 1e-9):.2f}")

    if bad_files:
        _write_bad_files(Path(args.bad_files), bad_files)
        print(f"bad file report: {args.bad_files}")

    if index_records:
        index_path = Path(args.index_file) if args.index_file else Path(args.output_dir) / "index.jsonl"
        _write_index(index_path, index_records)
        print(f"index written: {index_path}")

    bad_bearings = verify_t_continuity(args.output_dir)
    if bad_bearings:
        _write_bad_bearings(Path(args.bad_bearings), bad_bearings)
        print(f"[WARN] {len(bad_bearings)} bearings have non-contiguous t values -> {args.bad_bearings}")
    else:
        print("[OK] bearing t continuity check passed")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
