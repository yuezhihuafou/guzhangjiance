import os
import csv
import json
import re
import hashlib
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, random_split


class LieGroupDataset(Dataset):
    """
    閺夊海鍏㈤悧鐟扮窙閺佺増宓侀梿?
    姒涙?娴?`cwru_processed/signals.npy` 娑?`cwru_processed/labels.npy` 閸旂姾娴囬弫鐗堝祦閿?    瑜般垻濮搁崑鍥х暰娑?
        signals: (N, 2, L)
        labels:  (N,)

    閹稿鍙庣憴鍕瘱閿涘苯?濮ｅ繋閲滈弽閿嬫拱鏉╂稖? **閹稿?姘朵壕閻?鐝涢惃?Z-Score 閺嶅洤鍣崠?*:
        x_norm[c] = (x[c] - mean[c]) / std[c]
    閸忔湹鑵?mean/std 閸?**鐠?绮岀€涙劙娉?* 娑撳﹥瀵滈柅姘朵壕缂佺喕?瀵版鍩岄敍灞借嫙閸?val/test 娑撳﹤?閻劊??    """

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        condition_ids: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()

        self.signals = signals
        self.labels = labels.astype(np.int64)
        self.indices = indices.astype(np.int64)
        self.condition_ids = condition_ids if condition_ids is not None else None

        # (2,) 闁岸浜鹃崸鍥?闂寸瑢閺傜懓妯?
        self.channel_mean = channel_mean.reshape(2, 1)
        self.channel_std = channel_std.reshape(2, 1)

    def __len__(self) -> int:
        return self.indices.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = self.indices[idx]
        x = self.signals[real_idx]  # (2, L)
        y = self.labels[real_idx]

        # Z-Score 閺嶅洤鍣崠鏍电窗閹稿?姘朵壕閻?鐝?
        x = (x - self.channel_mean) / (self.channel_std + 1e-8)

        x_tensor = torch.from_numpy(x.astype(np.float32))
        y_tensor = torch.tensor(y, dtype=torch.long)
        return x_tensor, y_tensor


class CWRUMultiTaskDataset(Dataset):
    """
    CWRU 婢舵矮鎹㈤崝鈩冩殶閹?娉﹂敍?    - risk: 娴滃苯鍨庣猾?(0/1)
    - fault: 閸ユ稑鍨庣猾?(0/1/2/3)
    - condition: 瀹搞儱鍠岄崚鍡欒 (閻?load+rpm 缂傛牜鐖?
    """

    def __init__(
        self,
        signals: np.ndarray,
        risk_labels: np.ndarray,
        fault_labels: np.ndarray,
        condition_labels: np.ndarray,
        condition_ids: np.ndarray,
        sample_metadata: List[Dict[str, Any]],
        indices: np.ndarray,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        fault_subgroup_keys: Optional[np.ndarray] = None,
        fault_subgroup_weights: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.signals = signals
        self.risk_labels = risk_labels.astype(np.float32)
        self.fault_labels = fault_labels.astype(np.int64)
        self.condition_labels = condition_labels.astype(np.int64)
        self.condition_ids = np.array(condition_ids, dtype=object)
        self.sample_metadata = list(sample_metadata)
        self.indices = indices.astype(np.int64)
        self.channel_mean = channel_mean.reshape(2, 1)
        self.channel_std = channel_std.reshape(2, 1)
        if fault_subgroup_keys is None:
            fault_subgroup_keys = np.array(["fault_unknown"] * self.signals.shape[0], dtype=object)
        if fault_subgroup_weights is None:
            fault_subgroup_weights = np.ones(self.signals.shape[0], dtype=np.float32)
        self.fault_subgroup_keys = np.array(fault_subgroup_keys, dtype=object)
        self.fault_subgroup_weights = np.asarray(fault_subgroup_weights, dtype=np.float32)

    def __len__(self) -> int:
        return self.indices.shape[0]

    def __getitem__(self, idx: int):
        real_idx = int(self.indices[idx])
        x = self.signals[real_idx]
        x = (x - self.channel_mean) / (self.channel_std + 1e-8)

        targets = {
            "risk": torch.tensor(self.risk_labels[real_idx], dtype=torch.float32),
            "fault": torch.tensor(self.fault_labels[real_idx], dtype=torch.long),
            "condition": torch.tensor(self.condition_labels[real_idx], dtype=torch.long),
        }
        raw_meta = self.sample_metadata[real_idx] if real_idx < len(self.sample_metadata) else {}
        sensor_location = raw_meta.get("sensor_location", "unknown")
        if sensor_location in (None, ""):
            sensor_location = "unknown"
        sampling_rate = raw_meta.get("sampling_rate", 0)
        if sampling_rate in (None, ""):
            sampling_rate = 0
        fault_diameter = raw_meta.get("fault_diameter", 0.0)
        if fault_diameter in (None, ""):
            fault_diameter = 0.0
        load_hp = raw_meta.get("load_hp", -1)
        if load_hp in (None, ""):
            load_hp = -1
        rpm = raw_meta.get("rpm", -1)
        if rpm in (None, ""):
            rpm = -1
        relative_path = (
            raw_meta.get("relative_path")
            or raw_meta.get("filepath")
            or f"sample_{real_idx}"
        )
        meta = {
            "condition_id": str(self.condition_ids[real_idx]),
            "fault_label": int(self.fault_labels[real_idx]),
            "risk_binary": int(self.risk_labels[real_idx]),
            "sample_id": real_idx,
            "domain_id": "cwru",
            "relative_path": str(relative_path),
            "sensor_location": str(sensor_location),
            "sampling_rate": int(sampling_rate),
            "fault_diameter": float(fault_diameter),
            "load_hp": int(load_hp),
            "rpm": int(rpm),
            "fault_subgroup_key": str(self.fault_subgroup_keys[real_idx]),
            "fault_subgroup_weight": float(self.fault_subgroup_weights[real_idx]),
        }
        return torch.from_numpy(x.astype(np.float32)), targets, meta


class FileChunkBatchSampler(Sampler[List[int]]):
    """閹稿鏋冩禒璺哄瀼閻楀洨绮嶉幋?batch閿涙碍鐦℃稉?batch 閻㈠崬?娑?鏋冩禒鍓佸濞堝灚瀚鹃幋鎰剁礉娓氬じ绨崑姘卞濞堢數楠囬懕姘値閻╂垹娼遍妴?"""

    def __init__(
        self,
        dataset: CWRUMultiTaskDataset,
        batch_size: int,
        chunk_size: int = 8,
        shuffle_groups: bool = True,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.chunk_size = max(1, min(int(chunk_size), self.batch_size))
        self.groups_per_batch = max(1, self.batch_size // self.chunk_size)
        self.shuffle_groups = bool(shuffle_groups)
        self.seed = int(seed)
        self._epoch = 0

        group_to_local_indices: Dict[str, List[int]] = {}
        for local_idx, real_idx in enumerate(self.dataset.indices.tolist()):
            raw_meta = self.dataset.sample_metadata[int(real_idx)] if int(real_idx) < len(self.dataset.sample_metadata) else {}
            group_key = (
                raw_meta.get("relative_path")
                or raw_meta.get("filepath")
                or f"sample_{int(real_idx)}"
            )
            group_to_local_indices.setdefault(str(group_key), []).append(int(local_idx))
        self.group_items: List[Tuple[str, List[int]]] = list(group_to_local_indices.items())
        self.group_segments: List[Tuple[str, List[List[int]]]] = []
        total_segments = 0
        for group_key, local_indices in self.group_items:
            segments = [
                local_indices[start : start + self.chunk_size]
                for start in range(0, len(local_indices), self.chunk_size)
            ]
            self.group_segments.append((group_key, segments))
            total_segments += len(segments)
        self._length = max(1, (total_segments + self.groups_per_batch - 1) // self.groups_per_batch)

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        items = list(self.group_segments)
        if self.shuffle_groups:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(items)
        else:
            rng = None

        segments: List[List[int]] = []
        for _, local_segments in items:
            segs = list(local_segments)
            if rng is not None and len(segs) > 1:
                rng.shuffle(segs)
            segments.extend(segs)

        for start in range(0, len(segments), self.groups_per_batch):
            batch_segments = segments[start : start + self.groups_per_batch]
            batch: List[int] = []
            for seg in batch_segments:
                batch.extend(seg)
            if batch:
                yield batch


def _contract_warn(message: str, warnings: Optional[List[str]] = None) -> None:
    text = str(message)
    print(f"[CONTRACT_WARN] {text}")
    if warnings is not None:
        warnings.append(text)


def _is_missing_contract_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _validate_sample_contract_fields(
    samples: List[Dict[str, Any]],
    required_fields: List[str],
    split_name: str,
    warnings: List[str],
) -> None:
    total = len(samples)
    if total == 0:
        _contract_warn(f"{split_name}: empty split, no samples for contract validation.", warnings)
        return
    for field in required_fields:
        missing = 0
        for sample in samples:
            if field not in sample or _is_missing_contract_value(sample.get(field)):
                missing += 1
        if missing > 0:
            _contract_warn(
                f"{split_name}: missing field '{field}' in {missing}/{total} samples; keeping compatibility mode.",
                warnings,
            )


def _attach_contract_warnings(datasets: List[Dataset], warnings: List[str]) -> None:
    deduped = list(dict.fromkeys(str(w) for w in warnings if str(w).strip()))
    for dataset in datasets:
        setattr(dataset, "contract_warnings", deduped)


def _stable_hash_strings(items: List[str]) -> str:
    h = hashlib.sha1()
    for item in sorted(str(x) for x in items):
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _counts_from_values(values: List[Any]) -> Dict[str, int]:
    if len(values) == 0:
        return {}
    uniq, counts = np.unique(np.asarray(values, dtype=object), return_counts=True)
    return {str(k): int(v) for k, v in zip(uniq.tolist(), counts.tolist())}


def _sample_missing_count(sample: Dict[str, Any], field: str) -> int:
    value = sample.get(field)
    if field == "fault_label":
        if _is_missing_contract_value(value):
            return 1
        try:
            return 1 if int(value) < 0 else 0
        except Exception:
            return 1
    if field == "risk_binary":
        if _is_missing_contract_value(value):
            return 1
        try:
            return 0 if int(value) in (0, 1) else 1
        except Exception:
            return 1
    return 1 if _is_missing_contract_value(value) else 0


def _build_sound_split_summary(split_name: str, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    source_items = [
        str(
            s.get("npz_path")
            or s.get("filepath")
            or s.get("relative_path")
            or s.get("bearing_id")
            or f"{split_name}_sample"
        )
        for s in samples
    ]
    condition_ids = [
        str(s.get("condition_id", "unknown") or "unknown")
        for s in samples
        if not _is_missing_contract_value(s.get("condition_id"))
    ]
    bearing_ids = [
        str(s.get("bearing_id"))
        for s in samples
        if not _is_missing_contract_value(s.get("bearing_id"))
    ]
    fault_labels: List[int] = []
    risk_binary: List[int] = []
    for s in samples:
        if _sample_missing_count(s, "fault_label") == 0:
            fault_labels.append(int(s.get("fault_label")))
        if _sample_missing_count(s, "risk_binary") == 0:
            risk_binary.append(int(s.get("risk_binary")))
    field_missing_counts = {
        field: int(sum(_sample_missing_count(s, field) for s in samples))
        for field in ("bearing_id", "condition_id", "fault_label", "risk_binary", "domain_id")
    }
    return {
        "split": str(split_name),
        "n_samples": int(len(samples)),
        "n_unique_bearings": int(len(set(bearing_ids))),
        "n_unique_conditions": int(len(set(condition_ids))),
        "bearing_id_dist": _counts_from_values(bearing_ids),
        "condition_id_dist": _counts_from_values(condition_ids),
        "fault_label_dist": _counts_from_values(fault_labels),
        "risk_binary_dist": _counts_from_values(risk_binary),
        "field_missing_counts": field_missing_counts,
        "source_hash": _stable_hash_strings(source_items),
        "source_preview": source_items[:5],
    }


def _build_cwru_split_summary(
    split_name: str,
    indices: np.ndarray,
    condition_ids: np.ndarray,
    fault_labels: np.ndarray,
    risk_labels: np.ndarray,
    metadata: List[Dict[str, Any]],
) -> Dict[str, Any]:
    idx_list = [int(i) for i in np.asarray(indices, dtype=np.int64).tolist()]
    source_items: List[str] = []
    condition_values: List[str] = []
    fault_values: List[int] = []
    risk_values: List[int] = []
    missing_condition = 0
    for idx in idx_list:
        meta = metadata[idx] if idx < len(metadata) else {}
        source_items.append(
            str(meta.get("relative_path") or meta.get("filepath") or f"sample_{idx}")
        )
        cid = condition_ids[idx] if idx < len(condition_ids) else "unknown"
        if _is_missing_contract_value(cid):
            missing_condition += 1
        else:
            condition_values.append(str(cid))
        fault_values.append(int(fault_labels[idx]))
        risk_values.append(int(risk_labels[idx]))
    return {
        "split": str(split_name),
        "n_samples": int(len(idx_list)),
        "n_unique_conditions": int(len(set(condition_values))),
        "condition_id_dist": _counts_from_values(condition_values),
        "fault_label_dist": _counts_from_values(fault_values),
        "risk_binary_dist": _counts_from_values(risk_values),
        "field_missing_counts": {
            "domain_id": 0,
            "condition_id": int(missing_condition),
            "fault_label": 0,
            "risk_binary": 0,
        },
        "source_hash": _stable_hash_strings(source_items),
        "source_preview": source_items[:5],
    }


def _load_numpy_arrays(
    base_dir: str = "cwru_processed",
    signals_name: str = "signals.npy",
    labels_name: str = "labels.npy",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    娴犲孩瀵氱€规氨娲拌ぐ鏇炲鏉?numpy 閺佺増宓侀妴?    """
    signals_path = os.path.join(base_dir, signals_name)
    labels_path = os.path.join(base_dir, labels_name)

    if not os.path.exists(signals_path):
        raise FileNotFoundError(f"signals 閺傚洣娆㈡稉宥呯摠閸? {signals_path}")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"labels 閺傚洣娆㈡稉宥呯摠閸? {labels_path}")

    signals = np.load(signals_path)  # 閺堢喐婀滆ぐ銏㈠Ц: (N, 2, L)
    labels = np.load(labels_path)    # 閺堢喐婀滆ぐ銏㈠Ц: (N,)

    # 閸忕厧?閺冄呭/閸楁洟?姘朵壕閺佺増宓侀敍?N, L) 閹?(N, 1, L) -> (N, 2, L)
    if signals.ndim == 2:
        signals = np.stack([signals, signals], axis=1)
    elif signals.ndim == 3 and signals.shape[1] == 1:
        signals = np.concatenate([signals, signals], axis=1)

    if signals.ndim != 3 or signals.shape[1] != 2:
        raise ValueError(
            f"signals 閺堢喐婀滆ぐ銏㈠Ц娑?(N, 2, L)閿涘苯鐤勯梽鍛礋: {signals.shape}"
        )
    if labels.ndim != 1 or labels.shape[0] != signals.shape[0]:
        raise ValueError(
            f"labels 瑜般垻濮告稉?signals 娑撳秴灏柊? signals={signals.shape}, labels={labels.shape}"
        )

    return signals, labels


def _load_cwru_metadata(
    base_dir: str,
    n_samples: int,
) -> List[Dict[str, Any]]:
    metadata_path = os.path.join(base_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        return [{} for _ in range(n_samples)]

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, list):
        raise ValueError(f"metadata.json 閺嶇厧绱￠柨娆?: {metadata_path}")
    if len(metadata) != n_samples:
        raise ValueError(
            f"metadata.json 娑撳孩鐗遍張?鏆熸稉宥勭閼? meta={len(metadata)}, samples={n_samples}"
        )
    return metadata


def _load_cwru_condition_ids(
    base_dir: str,
    n_samples: int,
    metadata: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    if metadata is None:
        metadata = _load_cwru_metadata(base_dir=base_dir, n_samples=n_samples)

    cond_ids: List[str] = []
    for m in metadata:
        load_hp = m.get("load_hp", None)
        rpm = m.get("rpm", None)
        if load_hp is None or rpm is None:
            cond_ids.append("cwru_unknown")
        else:
            cond_ids.append(f"load{int(load_hp)}_rpm{int(rpm)}")
    return np.array(cond_ids, dtype=object)


def _load_cwru_group_ids(
    metadata: List[Dict[str, Any]],
    n_samples: int,
) -> np.ndarray:
    group_ids: List[str] = []
    for i in range(n_samples):
        meta = metadata[i] if i < len(metadata) else {}
        group_id = (
            meta.get("relative_path")
            or meta.get("filepath")
            or f"sample_{i}"
        )
        group_ids.append(str(group_id))
    return np.array(group_ids, dtype=object)


def _split_random_by_group(
    group_ids: np.ndarray,
    split_ratio: Tuple[float, float, float],
    seed: int = 42,
    shuffle: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    group_to_indices: Dict[str, List[int]] = {}
    for idx, group_id in enumerate(np.asarray(group_ids, dtype=object)):
        group_to_indices.setdefault(str(group_id), []).append(int(idx))
    if len(group_to_indices) < 3:
        raise ValueError("group-level random split 閼峰啿鐨棁?鐟?3 娑?绗夐崥?group")

    groups = list(group_to_indices.keys())
    if shuffle:
        rng = np.random.default_rng(seed=seed)
        rng.shuffle(groups)
    groups.sort(key=lambda gid: len(group_to_indices[gid]), reverse=True)

    n_samples = int(sum(len(v) for v in group_to_indices.values()))
    target_counts = np.array(
        [
            int(n_samples * split_ratio[0]),
            int(n_samples * split_ratio[1]),
            n_samples - int(n_samples * split_ratio[0]) - int(n_samples * split_ratio[1]),
        ],
        dtype=np.int64,
    )
    split_groups: List[List[str]] = [[], [], []]
    split_counts = np.zeros(3, dtype=np.int64)

    for gid in groups:
        group_size = len(group_to_indices[gid])
        remaining = target_counts - split_counts
        candidate_order = np.argsort(-remaining)
        chosen_split = None
        for split_idx in candidate_order.tolist():
            if remaining[split_idx] > 0:
                chosen_split = int(split_idx)
                break
        if chosen_split is None:
            chosen_split = int(np.argmin(split_counts))
        split_groups[chosen_split].append(gid)
        split_counts[chosen_split] += group_size

    def _materialize(selected_groups: List[str]) -> np.ndarray:
        indices: List[int] = []
        for gid in selected_groups:
            indices.extend(group_to_indices[gid])
        return np.array(sorted(indices), dtype=np.int64)

    train_indices = _materialize(split_groups[0])
    val_indices = _materialize(split_groups[1])
    test_indices = _materialize(split_groups[2])
    if min(train_indices.size, val_indices.size, test_indices.size) == 0:
        raise ValueError("group-level random split 娴溠呮晸娴滃棛鈹栫€涙劙娉﹂敍宀?濡?閺?group 閺佷即鍣洪幋?split_ratio")
    return train_indices, val_indices, test_indices


def _calculate_cwru_fault_frequencies(rpm: float) -> List[float]:
    fr = float(rpm) / 60.0
    d = 7.94
    D = 39.04
    n = 9.0
    ratio = d / D
    bpfi = (n / 2.0) * fr * (1.0 + ratio)
    bpfo = (n / 2.0) * fr * (1.0 - ratio)
    bsf = (D / (2.0 * d)) * fr * (1.0 - ratio ** 2)
    ftf = 0.5 * fr * (1.0 - ratio)
    return [bpfi, bpfo, bsf, ftf]


def _build_cwru_harmonic_channel(
    raw_signals: np.ndarray,
    metadata: List[Dict[str, Any]],
    harmonic_orders: Tuple[int, ...] = (1, 2, 3),
    bandwidth_hz: float = 5.0,
) -> np.ndarray:
    n_samples, signal_len = raw_signals.shape
    enhanced = np.zeros((n_samples, signal_len), dtype=np.float32)
    for i in range(n_samples):
        signal = raw_signals[i].astype(np.float32, copy=False)
        meta = metadata[i] if i < len(metadata) else {}
        sampling_rate = float(meta.get("sampling_rate", 0) or 12000.0)
        rpm = float(meta.get("rpm", 0) or 1750.0)
        freqs = np.fft.rfftfreq(signal_len, d=1.0 / sampling_rate)
        spectrum = np.fft.rfft(signal)
        mask = np.zeros(freqs.shape, dtype=bool)
        for base_freq in _calculate_cwru_fault_frequencies(rpm):
            for order in harmonic_orders:
                center = float(base_freq) * float(order)
                if center <= 0.0 or center > freqs[-1]:
                    continue
                mask |= np.abs(freqs - center) <= float(bandwidth_hz)
        if not np.any(mask):
            continue
        masked_spectrum = np.where(mask, spectrum, 0.0)
        enhanced[i] = np.fft.irfft(masked_spectrum, n=signal_len).astype(np.float32)
    return enhanced


def _apply_cwru_input_mode(
    signals: np.ndarray,
    metadata: List[Dict[str, Any]],
    input_mode: str = "raw_harmonic",
    harmonic_orders: Tuple[int, ...] = (1, 2, 3),
    harmonic_bandwidth_hz: float = 5.0,
) -> np.ndarray:
    if input_mode in ("raw", "as_is"):
        return signals
    if input_mode != "raw_harmonic":
        raise ValueError(f"unsupported cwru input_mode: {input_mode}")
    base_signals = np.asarray(signals[:, 0, :], dtype=np.float32)
    harmonic_channel = _build_cwru_harmonic_channel(
        raw_signals=base_signals,
        metadata=metadata,
        harmonic_orders=tuple(int(x) for x in harmonic_orders),
        bandwidth_hz=float(harmonic_bandwidth_hz),
    )
    out = np.array(signals, copy=True)
    out[:, 1, :] = harmonic_channel
    return out


def _build_cwru_fault_subgroup_keys(
    metadata: List[Dict[str, Any]],
    fault_labels: np.ndarray,
) -> np.ndarray:
    subgroup_keys: List[str] = []
    for i, m in enumerate(metadata):
        fault_label = int(fault_labels[i])
        if fault_label <= 0:
            subgroup_keys.append("fault0|normal")
            continue
        sensor_location = m.get("sensor_location", "unknown")
        if sensor_location in (None, ""):
            sensor_location = "unknown"
        sampling_rate = int(m.get("sampling_rate", 0) or 0)
        fault_diameter = float(m.get("fault_diameter", 0.0) or 0.0)
        subgroup_keys.append(
            f"fault{fault_label}|sensor={sensor_location}|sr={sampling_rate}|diam={fault_diameter:.4f}"
        )
    return np.array(subgroup_keys, dtype=object)


def _build_cwru_fault_subgroup_weights(
    train_indices: np.ndarray,
    metadata: List[Dict[str, Any]],
    fault_labels: np.ndarray,
    subgroup_keys: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    weights = np.ones(len(metadata), dtype=np.float32)
    key_to_files: Dict[str, set] = {}
    for idx in np.asarray(train_indices, dtype=np.int64):
        if int(fault_labels[idx]) <= 0:
            continue
        key = str(subgroup_keys[idx])
        rel_path = (
            metadata[idx].get("relative_path")
            or metadata[idx].get("filepath")
            or f"sample_{int(idx)}"
        )
        key_to_files.setdefault(key, set()).add(str(rel_path))
    if not key_to_files:
        return weights, {}

    max_file_count = max(len(v) for v in key_to_files.values())
    key_to_weight: Dict[str, float] = {}
    for key, files in key_to_files.items():
        file_count = max(1, len(files))
        raw = float(np.sqrt(max_file_count / file_count))
        key_to_weight[key] = float(np.clip(raw, 1.0, 3.0))

    for i, key in enumerate(subgroup_keys):
        if int(fault_labels[i]) <= 0:
            continue
        weights[i] = float(key_to_weight.get(str(key), 1.0))
    return weights, key_to_weight


def get_cwru_multi_dataloaders(
    batch_size: int = 64,
    split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    base_dir: str = "cwru_processed",
    split_mode: str = "random",
    test_condition_id: Optional[str] = None,
    val_condition_id: Optional[str] = None,
    risk_semantics: str = "unified_binary",
    seed: int = 42,
    num_workers: int = 0,
    shuffle: bool = True,
    pin_memory: Optional[bool] = None,
    fault_subgroup_balance: bool = False,
    fault_agg_mode: str = "window",
    fault_agg_chunk_size: int = 8,
    cwru_input_mode: str = "raw_harmonic",
    cwru_harmonic_orders: Tuple[int, ...] = (1, 2, 3),
    cwru_harmonic_bandwidth_hz: float = 5.0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    signals, fault_labels = _load_numpy_arrays(base_dir=base_dir)
    n_samples = signals.shape[0]
    metadata = _load_cwru_metadata(base_dir=base_dir, n_samples=n_samples)
    signals = _apply_cwru_input_mode(
        signals=signals,
        metadata=metadata,
        input_mode=cwru_input_mode,
        harmonic_orders=cwru_harmonic_orders,
        harmonic_bandwidth_hz=cwru_harmonic_bandwidth_hz,
    )
    condition_ids = _load_cwru_condition_ids(
        base_dir=base_dir,
        n_samples=n_samples,
        metadata=metadata,
    )
    group_ids = _load_cwru_group_ids(metadata=metadata, n_samples=n_samples)

    if risk_semantics == "unified_binary":
        risk_labels = (fault_labels > 0).astype(np.int64)
    else:
        risk_labels = fault_labels.astype(np.int64)

    unique_conditions = sorted(str(c) for c in np.unique(condition_ids))
    cond_to_idx = {cid: i for i, cid in enumerate(unique_conditions)}
    condition_labels = np.array([cond_to_idx[str(c)] for c in condition_ids], dtype=np.int64)

    train_ratio, val_ratio, test_ratio = split_ratio
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"split_ratio 娑斿鎷拌箛鍛淬€忔稉?1閿涘苯缍嬮崜宥勮礋: {split_ratio}")

    if split_mode not in ("random", "leave_one_condition_out"):
        raise ValueError("split_mode 娴犲懏鏁幐?'random' 閹?'leave_one_condition_out'")

    if split_mode == "leave_one_condition_out":
        train_indices, val_indices, test_indices = _split_leave_one_condition_out(
            condition_ids=condition_ids,
            split_ratio=split_ratio,
            test_condition_id=test_condition_id,
            val_condition_id=val_condition_id,
            seed=seed,
        )
    else:
        train_indices, val_indices, test_indices = _split_random_by_group(
            group_ids=group_ids,
            split_ratio=split_ratio,
            seed=seed,
            shuffle=shuffle,
        )

    fault_subgroup_keys = _build_cwru_fault_subgroup_keys(metadata=metadata, fault_labels=fault_labels)
    if fault_subgroup_balance:
        fault_subgroup_weights, fault_subgroup_weight_map = _build_cwru_fault_subgroup_weights(
            train_indices=train_indices,
            metadata=metadata,
            fault_labels=fault_labels,
            subgroup_keys=fault_subgroup_keys,
        )
    else:
        fault_subgroup_weights = np.ones(n_samples, dtype=np.float32)
        fault_subgroup_weight_map = {}

    signals_train = signals[train_indices]
    channel_mean = signals_train.mean(axis=(0, 2))
    channel_std = signals_train.std(axis=(0, 2))

    train_dataset = CWRUMultiTaskDataset(
        signals=signals,
        risk_labels=risk_labels,
        fault_labels=fault_labels,
        condition_labels=condition_labels,
        condition_ids=condition_ids,
        sample_metadata=metadata,
        indices=train_indices,
        channel_mean=channel_mean,
        channel_std=channel_std,
        fault_subgroup_keys=fault_subgroup_keys,
        fault_subgroup_weights=fault_subgroup_weights,
    )
    val_dataset = CWRUMultiTaskDataset(
        signals=signals,
        risk_labels=risk_labels,
        fault_labels=fault_labels,
        condition_labels=condition_labels,
        condition_ids=condition_ids,
        sample_metadata=metadata,
        indices=val_indices,
        channel_mean=channel_mean,
        channel_std=channel_std,
        fault_subgroup_keys=fault_subgroup_keys,
        fault_subgroup_weights=fault_subgroup_weights,
    )
    test_dataset = CWRUMultiTaskDataset(
        signals=signals,
        risk_labels=risk_labels,
        fault_labels=fault_labels,
        condition_labels=condition_labels,
        condition_ids=condition_ids,
        sample_metadata=metadata,
        indices=test_indices,
        channel_mean=channel_mean,
        channel_std=channel_std,
        fault_subgroup_keys=fault_subgroup_keys,
        fault_subgroup_weights=fault_subgroup_weights,
    )

    # Expose condition vocab and subgroup weights to caller.
    train_dataset.condition_vocab = unique_conditions
    val_dataset.condition_vocab = unique_conditions
    test_dataset.condition_vocab = unique_conditions
    train_dataset.fault_subgroup_weight_map = fault_subgroup_weight_map
    val_dataset.fault_subgroup_weight_map = fault_subgroup_weight_map
    test_dataset.fault_subgroup_weight_map = fault_subgroup_weight_map

    train_summary = _build_cwru_split_summary(
        split_name="train",
        indices=train_indices,
        condition_ids=condition_ids,
        fault_labels=fault_labels,
        risk_labels=risk_labels,
        metadata=metadata,
    )
    val_summary = _build_cwru_split_summary(
        split_name="val",
        indices=val_indices,
        condition_ids=condition_ids,
        fault_labels=fault_labels,
        risk_labels=risk_labels,
        metadata=metadata,
    )
    test_summary = _build_cwru_split_summary(
        split_name="test",
        indices=test_indices,
        condition_ids=condition_ids,
        fault_labels=fault_labels,
        risk_labels=risk_labels,
        metadata=metadata,
    )
    train_dataset.split_summary = train_summary
    val_dataset.split_summary = val_summary
    test_dataset.split_summary = test_summary
    test_condition_keys = sorted(test_summary.get("condition_id_dist", {}).keys())
    val_condition_keys = sorted(val_summary.get("condition_id_dist", {}).keys())
    resolved_test_condition_id = test_condition_keys[0] if len(test_condition_keys) == 1 else test_condition_id
    resolved_val_condition_id = val_condition_keys[0] if len(val_condition_keys) == 1 else val_condition_id
    for dataset in (train_dataset, val_dataset, test_dataset):
        dataset.resolved_test_condition_id = resolved_test_condition_id
        dataset.resolved_val_condition_id = resolved_val_condition_id

    contract_warnings: List[str] = []
    if len(condition_ids) != n_samples:
        _contract_warn(
            f"cwru condition_id length mismatch: condition_ids={len(condition_ids)}, n_samples={n_samples}.",
            contract_warnings,
        )
    missing_condition = int(sum(1 for c in condition_ids if _is_missing_contract_value(c)))
    if missing_condition > 0:
        _contract_warn(
            f"cwru condition_id missing in {missing_condition}/{n_samples} samples.",
            contract_warnings,
        )
    _attach_contract_warnings([train_dataset, val_dataset, test_dataset], contract_warnings)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    def collate_fn(batch):
        x_list, target_list, meta_list = zip(*batch)
        x_batch = torch.stack(x_list)
        out_targets: Dict[str, torch.Tensor] = {
            "risk": torch.stack([t["risk"] for t in target_list]),
            "fault": torch.stack([t["fault"] for t in target_list]),
            "condition": torch.stack([t["condition"] for t in target_list]),
        }
        return x_batch, out_targets, list(meta_list)

    if fault_agg_mode not in ("window", "file_chunk"):
        raise ValueError(f"fault_agg_mode 娴犲懏鏁幐?'window' 閹?'file_chunk'閿涘苯缍嬮崜宥勮礋: {fault_agg_mode}")

    if fault_agg_mode == "file_chunk":
        train_batch_sampler = FileChunkBatchSampler(
            dataset=train_dataset,
            batch_size=batch_size,
            chunk_size=fault_agg_chunk_size,
            shuffle_groups=shuffle,
            seed=seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            collate_fn=collate_fn,
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader, test_loader


def get_dataloaders(
    batch_size: int = 64,
    split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    base_dir: str = "cwru_processed",
    split_mode: str = "random",
    master_labels_path: Optional[str] = None,
    label_source_policy: str = "any",
    label_version: str = "latest",
    risk_semantics: str = "unified_binary",
    test_condition_id: Optional[str] = None,
    val_condition_id: Optional[str] = None,
    seed: int = 42,
    num_workers: int = 0,
    shuffle: bool = True,
    pin_memory: Optional[bool] = None,
    cwru_input_mode: str = "raw_harmonic",
    cwru_harmonic_orders: Tuple[int, ...] = (1, 2, 3),
    cwru_harmonic_bandwidth_hz: float = 5.0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    閺嬪嫬缂?train/val/test 娑撳閲?DataLoader閵?
    閺嶅洤鍣崠鏍摜閻?
        - 閸忓牆婀拋?绮岀€涙劙娉︽稉濠?缁犳?姘朵壕缂佹潙瀹抽惃?mean/std:
            mean_c = mean(signals_train[:, c, :])
            std_c  = std(signals_train[:, c, :])
        - 閹?閺堝鐡欓梿鍡涘厴娴ｈ法鏁ら崥灞肩缂?mean/std閵?    """
    signals, labels = _load_numpy_arrays(base_dir=base_dir)
    metadata = _load_cwru_metadata(base_dir=base_dir, n_samples=signals.shape[0])
    signals = _apply_cwru_input_mode(
        signals=signals,
        metadata=metadata,
        input_mode=cwru_input_mode,
        harmonic_orders=cwru_harmonic_orders,
        harmonic_bandwidth_hz=cwru_harmonic_bandwidth_hz,
    )
    group_ids = _load_cwru_group_ids(metadata=metadata, n_samples=signals.shape[0])
    condition_ids = None

    # Prefer labels from master table when available.
    if master_labels_path and os.path.exists(master_labels_path):
        labels, condition_ids = _load_labels_from_master_table(
            master_labels_path=master_labels_path,
            n_samples=signals.shape[0],
            fallback_labels=labels,
            label_source_policy=label_source_policy,
            label_version=label_version,
        )

    # 缂佺喍绔?risk 鐠?绠熼敍?=healthy, 1=faulty
    if risk_semantics == "unified_binary":
        labels = (labels > 0).astype(np.int64)

    n_samples = signals.shape[0]

    train_ratio, val_ratio, test_ratio = split_ratio
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"split_ratio 娑斿鎷拌箛鍛淬€忔稉?1閿涘苯缍嬮崜宥勮礋: {split_ratio}")

    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val

    if split_mode not in ("random", "leave_one_condition_out"):
        raise ValueError("split_mode 娴犲懏鏁幐?'random' 閹?'leave_one_condition_out'")

    if split_mode == "leave_one_condition_out":
        if condition_ids is None:
            raise ValueError(
                "split_mode=leave_one_condition_out 闂?鐟?master_labels 娑?瀵橀崥?condition_id 鐎涙?"
            )
        train_indices, val_indices, test_indices = _split_leave_one_condition_out(
            condition_ids=condition_ids,
            split_ratio=split_ratio,
            test_condition_id=test_condition_id,
            val_condition_id=val_condition_id,
            seed=seed,
        )
    else:
        # 閻㈢喐鍨氶幍鎾茶础閸氬海娈戠槐銏犵穿
        train_indices, val_indices, test_indices = _split_random_by_group(
            group_ids=group_ids,
            split_ratio=split_ratio,
            seed=seed,
            shuffle=shuffle,
        )

    # 閸︺劏?缂佸啴娉︽稉濠?缁犳?姘朵壕閸у洤??/ 閺傜懓妯?
    # signals_train: (N_train, 2, L)
    signals_train = signals[train_indices]
    # 濞?(閺嶉攱婀? 闂€鍨) 缂佹潙瀹冲Ч鍌氶挬閸?-> (2,)
    channel_mean = signals_train.mean(axis=(0, 2))
    channel_std = signals_train.std(axis=(0, 2))

    # 閺嬪嫬缂?Dataset
    train_dataset = LieGroupDataset(
        signals, labels, train_indices, channel_mean, channel_std, condition_ids=condition_ids
    )
    val_dataset = LieGroupDataset(
        signals, labels, val_indices, channel_mean, channel_std, condition_ids=condition_ids
    )
    test_dataset = LieGroupDataset(
        signals, labels, test_indices, channel_mean, channel_std, condition_ids=condition_ids
    )

    summary_condition_ids = (
        np.array(condition_ids, dtype=object)
        if condition_ids is not None
        else np.array(["unknown"] * n_samples, dtype=object)
    )
    summary_fault_labels = labels.astype(np.int64)
    summary_risk_labels = labels.astype(np.int64)
    train_summary = _build_cwru_split_summary(
        split_name="train",
        indices=train_indices,
        condition_ids=summary_condition_ids,
        fault_labels=summary_fault_labels,
        risk_labels=summary_risk_labels,
        metadata=metadata,
    )
    val_summary = _build_cwru_split_summary(
        split_name="val",
        indices=val_indices,
        condition_ids=summary_condition_ids,
        fault_labels=summary_fault_labels,
        risk_labels=summary_risk_labels,
        metadata=metadata,
    )
    test_summary = _build_cwru_split_summary(
        split_name="test",
        indices=test_indices,
        condition_ids=summary_condition_ids,
        fault_labels=summary_fault_labels,
        risk_labels=summary_risk_labels,
        metadata=metadata,
    )
    train_dataset.split_summary = train_summary
    val_dataset.split_summary = val_summary
    test_dataset.split_summary = test_summary
    test_condition_keys = sorted(test_summary.get("condition_id_dist", {}).keys())
    val_condition_keys = sorted(val_summary.get("condition_id_dist", {}).keys())
    resolved_test_condition_id = test_condition_keys[0] if len(test_condition_keys) == 1 else test_condition_id
    resolved_val_condition_id = val_condition_keys[0] if len(val_condition_keys) == 1 else val_condition_id
    for dataset in (train_dataset, val_dataset, test_dataset):
        dataset.resolved_test_condition_id = resolved_test_condition_id
        dataset.resolved_val_condition_id = resolved_val_condition_id

    contract_warnings: List[str] = []
    _contract_warn(
        "cwru legacy dataloader (get_dataloaders) does not emit explicit batch meta "
        "for domain_id/condition_id/fault_label/risk_binary; schema is inferred.",
        contract_warnings,
    )
    if condition_ids is None:
        _contract_warn(
            "cwru dataset missing explicit condition_id (master_labels not provided); "
            "condition_id contract field will be implicit/unknown in this run.",
            contract_warnings,
        )
    _attach_contract_warnings([train_dataset, val_dataset, test_dataset], contract_warnings)

    # DataLoader params
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    return train_loader, val_loader, test_loader


def _load_labels_from_master_table(
    master_labels_path: str,
    n_samples: int,
    fallback_labels: np.ndarray,
    label_source_policy: str = "any",
    label_version: str = "latest",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    娴犲海绮烘稉?閺嶅洨?鐞涖劏?閸?fault_binary 娑?condition_id閵?    閺€?瀵旈幐?label_source / label_version 鏉╁洦鎶ら敍灞肩瑝濠娐ゅ喕鏉╁洦鎶ら弶鈥叉閺冨爼??閸?fallback_labels閵?    """
    rows: List[Dict[str, str]] = []
    with open(master_labels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        raise ValueError(f"master_labels 娑撹櫣鈹? {master_labels_path}")

    selected = rows
    if label_source_policy != "any":
        selected = [r for r in selected if r.get("label_source", "") == label_source_policy]
        if len(selected) == 0:
            raise ValueError(
                f"master_labels 鏉╁洦鎶ら崥搴濊礋缁? label_source_policy={label_source_policy}"
            )

    if label_version != "latest":
        selected = [r for r in selected if r.get("label_version", "") == label_version]
        if len(selected) == 0:
            raise ValueError(
                f"master_labels 鏉╁洦鎶ら崥搴濊礋缁? label_version={label_version}"
            )

    by_sample_id = {}
    for r in selected:
        sid = r.get("sample_id")
        if sid is not None and sid != "":
            try:
                by_sample_id[int(sid)] = r
            except ValueError:
                continue

    out_labels = np.asarray(fallback_labels, dtype=np.int64).copy()
    out_condition_ids = np.array(["unknown"] * n_samples, dtype=object)

    if len(by_sample_id) >= n_samples:
        for i in range(n_samples):
            r = by_sample_id.get(i)
            if r is None:
                continue
            fb = r.get("fault_binary")
            if fb not in (None, ""):
                out_labels[i] = int(float(fb))
            out_condition_ids[i] = r.get("condition_id", "unknown") or "unknown"
    else:
        if len(selected) != n_samples:
            raise ValueError(
                f"master_labels 閺嶉攱婀伴弫棰佺瑝閸栧綊鍘? selected={len(selected)}, n_samples={n_samples}"
            )
        for i, r in enumerate(selected):
            fb = r.get("fault_binary")
            if fb not in (None, ""):
                out_labels[i] = int(float(fb))
            out_condition_ids[i] = r.get("condition_id", "unknown") or "unknown"

    return out_labels, out_condition_ids


def _split_leave_one_condition_out(
    condition_ids: np.ndarray,
    split_ratio: Tuple[float, float, float],
    test_condition_id: Optional[str] = None,
    val_condition_id: Optional[str] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split by condition: one condition for test, one for val, rest for train."""
    unique_conditions = np.unique(condition_ids)
    if unique_conditions.shape[0] < 2:
        raise ValueError("leave_one_condition_out requires at least 2 unique conditions")

    cond_to_idx: Dict[str, np.ndarray] = {
        str(cond): np.where(condition_ids == cond)[0] for cond in unique_conditions
    }
    sorted_conditions = sorted(
        cond_to_idx.keys(),
        key=lambda c: cond_to_idx[c].shape[0],
        reverse=True,
    )

    if test_condition_id is None:
        test_condition_id = sorted_conditions[0]
    if test_condition_id not in cond_to_idx:
        raise ValueError(f"test_condition_id not found: {test_condition_id}")

    remaining = [c for c in sorted_conditions if c != test_condition_id]
    if val_condition_id is None:
        val_condition_id = remaining[0] if len(remaining) > 0 else None
    if val_condition_id is None:
        raise ValueError("cannot build validation condition; need at least 2 conditions")
    if val_condition_id == test_condition_id:
        raise ValueError("val_condition_id must be different from test_condition_id")
    if val_condition_id not in cond_to_idx:
        raise ValueError(f"val_condition_id not found: {val_condition_id}")

    test_indices = cond_to_idx[test_condition_id]
    val_indices = cond_to_idx[val_condition_id]

    train_indices = []
    for c in sorted_conditions:
        if c in (test_condition_id, val_condition_id):
            continue
        train_indices.append(cond_to_idx[c])
    if len(train_indices) == 0:
        # only two conditions left: split val condition into train/val
        base = cond_to_idx[val_condition_id].copy()
        rng = np.random.default_rng(seed=seed)
        rng.shuffle(base)
        denom = max(1e-8, (split_ratio[0] + split_ratio[1]))
        n_train = int(base.shape[0] * (split_ratio[0] / denom))
        train_indices = base[:n_train]
        val_indices = base[n_train:]
    else:
        train_indices = np.concatenate(train_indices, axis=0)

    return (
        train_indices.astype(np.int64),
        val_indices.astype(np.int64),
        test_indices.astype(np.int64),
    )


def _filter_samples_by_fault_label(samples: list) -> list:
    """鏉╁洦鎶ら幒?fault_label==-1 閻ㄥ嫭鐗遍張?绱濇穱婵婄槈 cls 娴犺濮熸禒鍛暏閺堝鐖ｇ粵鐐壉閺?绱欐稉?NPZ 娑?娑?鐎电懓绨查敍澶??"""
    filtered = []
    for s in samples:
        npz_path = s['npz_path']
        try:
            with np.load(npz_path) as data:
                lb = int(data['fault_label']) if 'fault_label' in data else -1
        except Exception:
            lb = -1
        if lb >= 0:
            filtered.append(s)
    return filtered


def get_sound_api_cache_dataloaders(
    batch_size: int = 64,
    split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    cache_dir: str = "datasets/sound_api/cache_npz",
    index_path: Optional[str] = None,
    split_mode: str = "bearing",
    condition_map_path: Optional[str] = None,
    condition_policy: str = "xjtu_3cond",
    test_condition_id: Optional[str] = None,
    val_condition_id: Optional[str] = None,
    task: str = 'hi',
    risk_semantics: str = "unified_binary",
    use_condition_weight: bool = True,
    horizon: Optional[int] = None,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    閺嬪嫬缂撻崺杞扮艾 sound_api_cache 閻?train/val/test DataLoader
    
    娴ｈ法鏁?bearing-level split閿涙碍瀵?bearing_id 閸掑棛绮嶉崚鍥у瀻閿涘奔绻氱拠浣告倱娑? bearing 閻ㄥ嫭澧嶉張澶嬬壉閺?婀崥灞肩鐎涙劙娉﹂妴?    task=='cls' 閺冩湹绱版潻鍥ㄦ姢閹?fault_label==-1 閻ㄥ嫭鐗遍張?绱濇穱婵婄槈閸掑棛琚弽鍥?娑?NPZ 娑?娑?鐎电懓绨查妴?    
    Args:
        batch_size: 閹电懓銇囩亸?        split_ratio: (train, val, test) 濮ｆ柧绶?
        cache_dir: NPZ 缂傛挸鐡ㄩ惄?缍?
        index_path: index.csv 鐠?绶為敍鍫濆讲闁绱濇俊鍌涚亯閹绘劒绶甸崚娆庣矤缁便垹绱╅崝鐘烘祰閿涘苯鎯侀崚娆愬閹诲繒娲拌ぐ鏇礆
        task: 娴犺濮熺猾璇茬€?('hi', 'risk', 'cls')
        horizon: 妞嬪酣娅撴０鍕ゴ閻ㄥ嫭妞傞梻瀵哥崶閸欙綇绱欐禒鍛暏娴?risk 娴犺濮熼敍?        num_workers: DataLoader 瀹搞儰缍旀潻娑氣柤閺?        pin_memory: 閺?鎯佹担璺ㄦ暏 pin_memory
        seed: 闂呭繑婧€缁夊秴鐡欓敍鍫㈡暏娴?bearing-level split閿?    
    Returns:
        train_loader, val_loader, test_loader
    """
    from dl.sound_api_cache_dataset import (
        SoundAPICacheDataset,
        load_samples_from_index,
        load_samples_from_cache_dir,
        split_by_bearing,
        resolve_fault_label_from_f_source,
    )
    
    # 閸旂姾娴囬弽閿嬫拱閸掓銆?
    if index_path and os.path.exists(index_path):
        print(f"娴犲海鍌ㄥ鏇熸瀮娴犺泛濮炴潪? {index_path}")
        samples = load_samples_from_index(index_path, cache_dir)
    else:
        print(f"閹?寮跨紓鎾崇摠閻?缍? {cache_dir}")
        samples = load_samples_from_cache_dir(cache_dir)
    
    if len(samples) == 0:
        raise ValueError(f"閺?澹橀崚棰佹崲娴ｆ洘鐗遍張?婀惄?缍? {cache_dir}")
    
    print(f"閹垫儳鍩?{len(samples)} 娑?鐗遍張?")
    
    # task in {'risk','cls'} 閺冭泛宸遍崚鍓佹埂鐎圭偞鐖ｇ粵鎾呯窗
    # Prefer NPZ fault_label first, then fallback sources.
    if task in ('risk', 'cls'):
        print(f"{task} 娴犺濮熼敍姘繁閸掓湹濞囬悽銊ф埂鐎圭偞鐖ｇ粵鎾呯礄娴兼ê鍘?NPZ.fault_label閿涘瞼宸辨径鍗炴礀闁? sidecar閿?..")
        fallback_cnt = 0
        for s in samples:
            fault_label = -1
            npz_path = s['npz_path']
            try:
                with np.load(npz_path) as data:
                    if 'fault_label' in data:
                        fault_label = int(data['fault_label'])
            except Exception:
                fault_label = -1
            if fault_label < 0:
                fault_label = resolve_fault_label_from_f_source(npz_path)
                fallback_cnt += 1
            s['fault_label'] = fault_label
        n_before = len(samples)
        samples = [s for s in samples if s['fault_label'] >= 0]
        dropped = n_before - len(samples)
        if dropped > 0:
            print(f"  瀹稿弶甯撻梽銈嗘￥濞夋洑绮?.f sidecar 鐟欙絾鐎介弽鍥?閻ㄥ嫭鐗遍張? {dropped} 娑?")
        print(f"  sidecar 閸ョ偤??鐟欙絾鐎藉▎鈩冩殶: {fallback_cnt}")
        if len(samples) == 0:
            raise ValueError(
                "閺冪姵婀侀弫鍫㈡埂鐎圭偞鐖ｇ粵淇?鍌?绾?? NPZ 閻?build_sound_api_cache 娴?convert_mc_to_api_json 閻?JSON 閺嬪嫬缂撻敍?"
                "娑?.f 娓氀勬箒 sidecar .json 閸?health_label/fault_label閵?"
            )
        n_fault = sum(1 for s in samples if int(s['fault_label']) > 0)
        n_normal = len(samples) - n_fault
        print(f"  娣囨繄鏆€閺堝鐖ｇ粵鐐壉閺? {len(samples)} 娑?")
        print(f"  閺嶅洨?閸掑棗绔? normal={n_normal}, fault={n_fault}")
    
    # 缂佺喍绔寸悰銉╃秷 data contract: domain_id / condition_id
    cond_map = _load_condition_map(condition_map_path) if condition_map_path else {}
    for s in samples:
        s["domain_id"] = "sound_api_cache"
        s["condition_id"] = _resolve_sound_condition_id(
            sample=s,
            condition_map=cond_map,
            condition_policy=condition_policy,
        )

    # bearing-level split / leave-one-condition-out
    if split_mode == "leave_one_condition_out":
        train_samples, val_samples, test_samples = _split_sound_samples_by_condition(
            samples=samples,
            test_condition_id=test_condition_id,
            val_condition_id=val_condition_id,
            split_ratio=split_ratio,
            seed=seed,
        )
    else:
        train_samples, val_samples, test_samples = split_by_bearing(
            samples, split_ratio=split_ratio, seed=seed, verbose=True
        )
    
    split_tag = "condition-level" if split_mode == "leave_one_condition_out" else "bearing-level"
    print(f"閺佺増宓侀梿鍡楀灊閸?({split_tag}):")
    print(f"  鐠?绮岄梿? {len(train_samples)} 閺嶉攱婀?({len(set(s['bearing_id'] for s in train_samples))} bearings)")
    print(f"  妤犲矁鐦夐梿? {len(val_samples)} 閺嶉攱婀?({len(set(s['bearing_id'] for s in val_samples))} bearings)")
    print(f"  濞村鐦梿? {len(test_samples)} 閺嶉攱婀?({len(set(s['bearing_id'] for s in test_samples))} bearings)")

    # Unified risk semantics + sample weighting from train split.
    if task == "risk" and risk_semantics == "unified_binary":
        def _rb(sample: Dict) -> int:
            fl = int(sample.get("fault_label", -1))
            return 1 if fl > 0 else 0

        class_counts: Dict[int, int] = {0: 0, 1: 0}
        cond_counts: Dict[str, int] = {}
        for s in train_samples:
            rb = _rb(s)
            class_counts[rb] = class_counts.get(rb, 0) + 1
            cid = str(s.get("condition_id", "unknown") or "unknown")
            cond_counts[cid] = cond_counts.get(cid, 0) + 1

        n_train = max(1, len(train_samples))
        w_class = {k: (n_train / max(1, v)) for k, v in class_counts.items()}

        def _assign_weights(target_samples: List[Dict]) -> None:
            for s in target_samples:
                rb = _rb(s)
                cid = str(s.get("condition_id", "unknown") or "unknown")
                w_c = w_class.get(rb, 1.0)
                if use_condition_weight:
                    w_cond = n_train / max(1, cond_counts.get(cid, 1))
                else:
                    w_cond = 1.0
                w = float(np.sqrt(w_c * w_cond))
                s["risk_binary"] = int(rb)
                s["sample_weight"] = float(np.clip(w, 0.5, 3.0))

        _assign_weights(train_samples)
        _assign_weights(val_samples)
        _assign_weights(test_samples)

    contract_warnings: List[str] = []
    required_fields = ["domain_id", "condition_id"]
    if task in ("risk", "multi"):
        required_fields.append("risk_binary")
    if task in ("cls", "multi"):
        required_fields.append("fault_label")
    _validate_sample_contract_fields(train_samples, required_fields, "sound_api_cache/train", contract_warnings)
    _validate_sample_contract_fields(val_samples, required_fields, "sound_api_cache/val", contract_warnings)
    _validate_sample_contract_fields(test_samples, required_fields, "sound_api_cache/test", contract_warnings)
    
    # 閸︺劏?缂佸啴娉︽稉濠?缁犳?姘朵壕閸у洤??閺傜懓妯婇敍鍫濈敨缂傛挸鐡ㄩ敍灞藉闁喎鎮楃紒?鍣告径宥?缂佸喛绱?
    print("鐠侊紕鐣荤拋?绮岄梿鍡欑埠鐠侊繝鍣?..")
    h = hashlib.sha1()
    h.update(f"{split_mode}|{task}|{len(train_samples)}".encode("utf-8"))
    train_paths = sorted(str(s.get("npz_path", "")) for s in train_samples)
    for p in train_paths:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    stats_key = h.hexdigest()[:16]
    stats_dir = Path(cache_dir) / "_stats_cache"
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_path = stats_dir / f"stats_{stats_key}.json"

    bad_npz_paths = set()
    if stats_path.exists():
        try:
            obj = json.loads(stats_path.read_text(encoding="utf-8"))
            channel_mean = np.array(obj["channel_mean"], dtype=np.float32)
            channel_std = np.array(obj["channel_std"], dtype=np.float32)
            bad_npz_paths = set(obj.get("bad_npz_paths", []))
            print(f"閸涙垝鑵戠紒鐔?闁插繒绱︾€? {stats_path.name}")
        except Exception:
            channel_mean = None
            channel_std = None
            bad_npz_paths = set()
    else:
        channel_mean = None
        channel_std = None

    if channel_mean is None or channel_std is None:
        train_volumes = []
        train_densities = []
        bad_npz_paths = set()
        for sample in train_samples:
            npz_path = sample['npz_path']
            try:
                with np.load(npz_path) as data:
                    x = data['x'].astype(np.float32)  # (2, 3000)
                train_volumes.append(x[0])  # log1p(volume)
                train_densities.append(x[1])  # density
            except (EOFError, OSError, ValueError):
                bad_npz_paths.add(str(npz_path))

        if len(train_volumes) == 0:
            raise ValueError("train split is empty or all NPZ files are unreadable")

        all_volumes = np.concatenate(train_volumes)
        all_densities = np.concatenate(train_densities)
        channel_mean = np.array([np.mean(all_volumes), np.mean(all_densities)], dtype=np.float32)
        channel_std = np.array([np.std(all_volumes), np.std(all_densities)], dtype=np.float32)

        stats_obj = {
            "channel_mean": channel_mean.tolist(),
            "channel_std": channel_std.tolist(),
            "bad_npz_paths": sorted(list(bad_npz_paths)),
        }
        stats_path.write_text(json.dumps(stats_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"缂佺喕?闁插繒绱︾€涙ê鍑￠崘娆忓弳: {stats_path.name}")

    if bad_npz_paths:
        n_bad = len(bad_npz_paths)
        train_samples = [s for s in train_samples if str(s['npz_path']) not in bad_npz_paths]
        val_samples = [s for s in val_samples if str(s['npz_path']) not in bad_npz_paths]
        test_samples = [s for s in test_samples if str(s['npz_path']) not in bad_npz_paths]
        print(f"瀹歌尪鐑︽潻?{n_bad} 娑?宕崸?娑撳秴鐣弫瀵告畱 NPZ 閺傚洣娆㈤敍鍫? EOFError: No data left in file閿?")
        print(f"  鏉╁洦鎶ら崥? 鐠?绮?{len(train_samples)}, 妤犲矁鐦?{len(val_samples)}, 濞村鐦?{len(test_samples)}")

    print(f"闁岸浜鹃崸鍥?? {channel_mean}")
    print(f"闁岸浜鹃弽鍥у櫙瀹? {channel_std}")
    
    # Build datasets
    train_dataset = SoundAPICacheDataset(
        cache_dir, train_samples, task=task, horizon=horizon,
        channel_mean=channel_mean, channel_std=channel_std
    )
    val_dataset = SoundAPICacheDataset(
        cache_dir, val_samples, task=task, horizon=horizon,
        channel_mean=channel_mean, channel_std=channel_std
    )
    test_dataset = SoundAPICacheDataset(
        cache_dir, test_samples, task=task, horizon=horizon,
        channel_mean=channel_mean, channel_std=channel_std
    )
    train_summary = _build_sound_split_summary("train", train_samples)
    val_summary = _build_sound_split_summary("val", val_samples)
    test_summary = _build_sound_split_summary("test", test_samples)
    train_dataset.split_summary = train_summary
    val_dataset.split_summary = val_summary
    test_dataset.split_summary = test_summary
    test_condition_keys = sorted(test_summary.get("condition_id_dist", {}).keys())
    val_condition_keys = sorted(val_summary.get("condition_id_dist", {}).keys())
    resolved_test_condition_id = test_condition_keys[0] if len(test_condition_keys) == 1 else test_condition_id
    resolved_val_condition_id = val_condition_keys[0] if len(val_condition_keys) == 1 else val_condition_id
    for dataset in (train_dataset, val_dataset, test_dataset):
        dataset.resolved_test_condition_id = resolved_test_condition_id
        dataset.resolved_val_condition_id = resolved_val_condition_id
    _attach_contract_warnings([train_dataset, val_dataset, test_dataset], contract_warnings)
    
    # DataLoader 闁氨鏁ら崣鍌涙殶閿涘潱um_workers>0 閺冩湹绻氶幐?worker 鏉╂稓鈻兼稉宥??閸戠尨绱?
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    
    # 鐎甸€涚艾閸栧懎鎯?meta 閻ㄥ嫭鏆熼幑?娉﹂敍宀勬付鐟曚浇鍤滅€规矮绠?collate_fn
    def collate_fn(batch):
        """婢跺嫮鎮婇崠鍛儓 meta 閻ㄥ嫭澹掑▎?"""
        x_list, y_list, meta_list = zip(*batch)
        x_batch = torch.stack(x_list)
        y_batch = torch.stack(y_list) if task != 'cls' else torch.tensor(y_list)
        return x_batch, y_batch, meta_list
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    
    return train_loader, val_loader, test_loader


def _load_condition_map(path: str) -> Dict[str, str]:
    """閸旂姾娴?bearing_id -> condition_id 閺勭姴鐨犻敍灞炬暜閹?.json / .csv閵?"""
    map_path = os.path.abspath(path)
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"condition_map 閺傚洣娆㈡稉宥呯摠閸? {map_path}")
    mapping: Dict[str, str] = {}
    if map_path.lower().endswith(".json"):
        with open(map_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            mapping = {str(k): str(v) for k, v in data.items()}
        elif isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                if "bearing_id" in row and "condition_id" in row:
                    mapping[str(row["bearing_id"])] = str(row["condition_id"])
    else:
        with open(map_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "bearing_id" in row and "condition_id" in row:
                    mapping[str(row["bearing_id"])] = str(row["condition_id"])
    if len(mapping) == 0:
        raise ValueError(f"condition_map 娑撹櫣鈹栭幋鏍ㄧ壐瀵繋绗夊锝団€? {map_path}")
    return mapping


def _infer_xjtu_condition_from_bearing_id(bearing_id: str) -> str:
    """
    XJTU 瀹搞儱鍠岄幒銊︽焽閿涘牓绮拋銈囩摜閻ｃ儻绱氶敍?    濮?5 娑?bearing 娑撹桨绔存稉?娼禒鍓佺矋閿涘本瀵?3 缂佸嫬鎯婇悳?妲х亸鍕煂 cond_1/2/3閵?    """
    m = re.search(r"\d+", str(bearing_id))
    if not m:
        return "unknown"
    bid = int(m.group(0))
    cond_idx = ((bid - 1) // 5) % 3 + 1
    return f"cond_{cond_idx}"


def _resolve_sound_condition_id(
    sample: Dict,
    condition_map: Dict[str, str],
    condition_policy: str = "xjtu_3cond",
) -> str:
    bid = str(sample.get("bearing_id", ""))
    if bid in condition_map:
        return condition_map[bid]
    if condition_policy == "xjtu_3cond":
        return _infer_xjtu_condition_from_bearing_id(bid)
    return "unknown"


def _split_sound_samples_by_condition(
    samples: List[Dict],
    test_condition_id: Optional[str],
    val_condition_id: Optional[str],
    split_ratio: Tuple[float, float, float],
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """閹?condition_id 閸掑洤鍨庨敍姘辨殌娑?閺夆€叉濞村鐦敍宀€鏆€娑?閺夆€叉妤犲矁鐦夐敍灞藉従娴ｆ瑨?缂佸啨??"""
    cond_groups: Dict[str, List[Dict]] = {}
    for s in samples:
        cid = str(s.get("condition_id", "unknown"))
        cond_groups.setdefault(cid, []).append(s)

    condition_ids = sorted(cond_groups.keys())
    if len(condition_ids) < 2:
        raise ValueError("leave_one_condition_out 閼峰啿鐨棁?鐟?2 娑?condition_id")

    if test_condition_id is None:
        # Default to condition with the largest sample count.
        test_condition_id = sorted(condition_ids, key=lambda c: len(cond_groups[c]), reverse=True)[0]
    if test_condition_id not in cond_groups:
        raise ValueError(f"test_condition_id 娑撳秴鐡ㄩ崷? {test_condition_id}")

    remaining = [c for c in condition_ids if c != test_condition_id]
    if val_condition_id is None:
        val_condition_id = remaining[0]
    if val_condition_id == test_condition_id:
        raise ValueError("val_condition_id must be different from test_condition_id")
    if val_condition_id not in cond_groups:
        raise ValueError(f"val_condition_id not found: {val_condition_id}")

    train_samples: List[Dict] = []
    for cid in remaining:
        if cid == val_condition_id:
            continue
        train_samples.extend(cond_groups[cid])
    val_samples = list(cond_groups[val_condition_id])
    test_samples = list(cond_groups[test_condition_id])

    if len(train_samples) == 0:
        # 閸?婀佹稉銈勯嚋瀹搞儱鍠岄弮璁圭礉閸︺劑鐛欑拠浣镐紣閸愰潧鍞撮柈銊﹀瘻濮ｆ柧绶ラ幏鍡曠闁劌鍨庣紒?train
        rng = np.random.default_rng(seed=seed)
        idx = np.arange(len(val_samples))
        rng.shuffle(idx)
        train_ratio = split_ratio[0] / max(1e-8, (split_ratio[0] + split_ratio[1]))
        n_train = int(len(val_samples) * train_ratio)
        train_idx = set(idx[:n_train].tolist())
        new_train, new_val = [], []
        for i, s in enumerate(val_samples):
            (new_train if i in train_idx else new_val).append(s)
        train_samples, val_samples = new_train, new_val

    print("\n" + "=" * 80)
    print("閺佺増宓侀梿鍡楀灊閸掑棙?閸?(Leave-One-Condition-Out)")
    print("=" * 80)
    print(f"濞村鐦銉ュ枌: {test_condition_id}, 妤犲矁鐦夊銉ュ枌: {val_condition_id}")
    print(f"鐠?绮岄梿? {len(train_samples)} | 妤犲矁鐦夐梿? {len(val_samples)} | 濞村鐦梿? {len(test_samples)}")
    print("=" * 80)
    return train_samples, val_samples, test_samples


__all__ = [
    "LieGroupDataset",
    "CWRUMultiTaskDataset",
    "get_dataloaders",
    "get_cwru_multi_dataloaders",
    "get_sound_api_cache_dataloaders",
]
