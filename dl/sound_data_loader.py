"""
声音能量曲线数据加载器 - 用于深度学习训练

将 tools/load_sound.py 加载的声音数据转换为深度学习格式：
- 输入：volume (能量) 和 density (密度) 曲线
- 输出：双通道张量 (2, L)，可直接用于 1D-CNN + ArcFace 训练
"""
import os
import json
import sys
from pathlib import Path
from typing import Tuple, Optional, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# 添加项目根目录到路径
ROOT_DIR = Path(__file__).parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.load_sound import SoundDataLoader


def _infer_condition_id_from_sample_name(sample_name: str) -> str:
    """
    从样本名推断工况标识。
    常见格式如 97_Normal_0 / 234_0，末尾数字通常对应负载档位。
    """
    parts = str(sample_name).split("_")
    if parts and parts[-1].isdigit():
        return f"load{parts[-1]}"
    return "unknown"


def _build_condition_id(load_hp, rpm, fallback: str = "unknown") -> str:
    """将 metadata 中的负载/转速统一为 condition_id。"""
    if load_hp is None and rpm is None:
        return fallback
    try:
        if load_hp is not None and rpm is not None:
            return f"load{int(float(load_hp))}_rpm{int(float(rpm))}"
        if load_hp is not None:
            return f"load{int(float(load_hp))}"
        return f"rpm{int(float(rpm))}"
    except (TypeError, ValueError):
        return fallback


def _parse_bearing_and_t(sample_name: str) -> Tuple[str, int]:
    parts = str(sample_name).split("_")
    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1]) or str(sample_name), int(parts[-1])
    return str(sample_name), 0


class SoundDataset(Dataset):
    """
    声音能量曲线数据集
    
    从 xlsx 文件加载声音数据，转换为双通道格式 (volume, density)
    形状: (2, L)，其中 L 通常是 3000
    """
    
    def __init__(
        self,
        sound_loader: SoundDataLoader,
        sample_names: List[str],
        labels: np.ndarray,
        condition_ids: List[str],
        sample_weights: np.ndarray,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        task: str = "arcface",
        domain_id: str = "cwru",
        use_log1p_volume: bool = True,
    ):
        """
        Args:
            sound_loader: SoundDataLoader 实例
            sample_names: 样本名称列表，如 ['97_Normal_0', '234_0', ...]
            labels: 对应的标签数组 (N,)
            channel_mean: (2,) 通道均值，用于标准化
            channel_std: (2,) 通道标准差，用于标准化
        """
        self.sound_loader = sound_loader
        self.sample_names = sample_names
        self.labels = labels.astype(np.int64)
        self.condition_ids = np.array(condition_ids, dtype=object)
        self.sample_weights = sample_weights.astype(np.float32)
        self.channel_mean = channel_mean.reshape(2, 1)
        self.channel_std = channel_std.reshape(2, 1)
        self.task = task
        self.domain_id = domain_id
        self.use_log1p_volume = bool(use_log1p_volume)
        # 与统一 data contract 对齐，便于 semantic_check 与后续扩展
        self.samples = []
        for name, label, cond_id, sw in zip(
            self.sample_names, self.labels, self.condition_ids, self.sample_weights
        ):
            bearing_id, t_idx = _parse_bearing_and_t(str(name))
            self.samples.append({
                "sample_name": str(name),
                "domain_id": self.domain_id,
                "condition_id": str(cond_id),
                "risk_binary": int(int(label) > 0),
                "sample_weight": float(sw),
                "bearing_id": str(bearing_id),
                "t": int(t_idx),
                "T": int(t_idx),
                "fault_label": int(label),
            })
        
    def __len__(self) -> int:
        return len(self.sample_names)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample_name = self.sample_names[idx]
        label = self.labels[idx]
        
        # 加载声音曲线
        curves = self.sound_loader.load_sound_curves(sample_name)
        if curves is None:
            raise ValueError(f"无法加载样本: {sample_name}")
        
        # 提取 volume 和 density，堆叠为双通道 (2, L)
        volume = curves['volume']  # (L,)
        density = curves['density']  # (L,)
        if self.use_log1p_volume:
            volume = np.log1p(np.clip(volume, 0.0, None))
        
        # 确保长度一致
        min_len = min(len(volume), len(density))
        volume = volume[:min_len]
        density = density[:min_len]
        
        x = np.stack([volume, density], axis=0)  # (2, L)
        
        # Z-Score 标准化：按通道独立
        x = (x - self.channel_mean) / (self.channel_std + 1e-8)
        
        x_tensor = torch.from_numpy(x.astype(np.float32))
        if self.task == "risk":
            y_tensor = torch.tensor(float(int(label) > 0), dtype=torch.float32)
        else:
            y_tensor = torch.tensor(label, dtype=torch.long)
        
        return x_tensor, y_tensor, self.samples[idx]


def _load_labels_from_metadata(
    sample_names: List[str],
    metadata_path: str = "cwru_processed/metadata.json",
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    从 metadata.json 中根据文件名匹配标签
    
    Args:
        sample_names: 样本名称列表，如 ['97_Normal_0', '234_0', ...]
        metadata_path: metadata.json 路径
        
    Returns:
        labels: (N,) 标签数组
        condition_ids: (N,) condition_id 数组
        如果 metadata 不可用则返回 None
    """
    if not os.path.exists(metadata_path):
        print(f"Warning: metadata.json 不存在: {metadata_path}")
        return None
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # 构建文件名 -> (标签, condition_id) 映射
    name_to_info: Dict[str, Tuple[int, str]] = {}
    for item in metadata:
        filename = str(item.get("filename", "")).replace(".mat", "")
        if not filename:
            continue
        label = int(item.get("fault_label", -1))
        cond_id = _build_condition_id(
            item.get("load_hp"),
            item.get("rpm"),
            fallback=_infer_condition_id_from_sample_name(filename),
        )
        name_to_info[filename] = (label, cond_id)
    
    # 匹配样本名称到标签
    labels: List[int] = []
    condition_ids: List[str] = []
    unmatched = []
    for name in sample_names:
        info = None
        if name in name_to_info:
            info = name_to_info[name]
        else:
            # 尝试去掉末尾分段匹配（如 '97_Normal_0' -> '97_Normal'）
            base_name = "_".join(name.split("_")[:-1])
            if base_name in name_to_info:
                info = name_to_info[base_name]
        if info is None:
            unmatched.append(name)
            labels.append(-1)
            condition_ids.append("unknown")
            continue
        labels.append(int(info[0]))
        condition_ids.append(str(info[1]))
    
    if unmatched:
        print(f"Warning: {len(unmatched)} 个样本无法匹配标签: {unmatched[:5]}...")
    
    labels = np.array(labels, dtype=np.int64)
    condition_ids_np = np.array(condition_ids, dtype=object)
    if (labels == -1).any():
        print(f"Warning: 存在 {np.sum(labels == -1)} 个未匹配的样本")
    
    return labels, condition_ids_np


def get_sound_dataloaders(
    batch_size: int = 64,
    split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    sound_data_dir: str = "声音能量曲线数据",
    metadata_path: str = "cwru_processed/metadata.json",
    task: str = "arcface",
    risk_semantics: str = "unified_binary",
    use_log1p_volume: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    shuffle: bool = True,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    构建基于声音数据的 train/val/test DataLoader
    
    Args:
        batch_size: 批大小
        split_ratio: (train, val, test) 比例
        sound_data_dir: 声音数据目录
        metadata_path: metadata.json 路径，用于获取标签
        num_workers: DataLoader 工作进程数
        shuffle: 是否打乱
        pin_memory: 是否使用 pin_memory
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # 初始化声音数据加载器
    sound_loader = SoundDataLoader(sound_data_dir)
    available_samples = sound_loader.get_available_files()
    
    if len(available_samples) == 0:
        raise ValueError(f"未找到任何声音数据样本在目录: {sound_data_dir}")
    
    print(f"找到 {len(available_samples)} 个声音数据样本")
    
    # 从 metadata 加载标签与工况
    label_cond = _load_labels_from_metadata(available_samples, metadata_path)
    if label_cond is None:
        raise ValueError("无法从 metadata.json 加载标签，请检查文件路径")
    labels, condition_ids = label_cond
    
    # 过滤掉标签为 -1 的样本（未匹配的）
    valid_mask = labels != -1
    valid_samples = [s for s, m in zip(available_samples, valid_mask) if m]
    valid_labels = labels[valid_mask]
    valid_condition_ids = condition_ids[valid_mask]
    
    if len(valid_samples) == 0:
        raise ValueError("没有有效的样本（所有样本都无法匹配标签）")
    
    print(f"有效样本数: {len(valid_samples)} (已过滤 {len(available_samples) - len(valid_samples)} 个未匹配样本)")

    if task == "risk" and risk_semantics == "unified_binary":
        valid_labels = (valid_labels > 0).astype(np.int64)
        n_pos = int((valid_labels > 0).sum())
        n_neg = int((valid_labels == 0).sum())
        print(f"risk 语义统一: normal={n_neg}, fault={n_pos}")
    cond_u, cond_c = np.unique(valid_condition_ids.astype(str), return_counts=True)
    cond_dist = {str(k): int(v) for k, v in zip(cond_u, cond_c)}
    print(f"condition_id 分布: {cond_dist}")
    if use_log1p_volume:
        print("sound 输入对齐: 使用 log1p(volume) + density")
    
    n_samples = len(valid_samples)
    
    # 计算各子集大小
    train_ratio, val_ratio, test_ratio = split_ratio
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"split_ratio 之和必须为 1，当前为: {split_ratio}")
    
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val
    
    # 生成切分索引
    if task == "risk":
        # 小样本强不平衡时，保证每个类别尽可能出现在 val/test
        rng = np.random.default_rng(seed=seed)
        train_parts: List[np.ndarray] = []
        val_parts: List[np.ndarray] = []
        test_parts: List[np.ndarray] = []
        unique_labels = sorted(np.unique(valid_labels).tolist())
        for lb in unique_labels:
            cls_idx = np.where(valid_labels == lb)[0]
            rng.shuffle(cls_idx)
            n_cls = len(cls_idx)
            n_tr = int(n_cls * train_ratio)
            n_va = int(n_cls * val_ratio)
            n_te = n_cls - n_tr - n_va
            if n_cls >= 3:
                n_va = max(1, n_va)
                n_te = max(1, n_te)
                n_tr = n_cls - n_va - n_te
                min_train = 2 if n_cls >= 4 else 1
                while n_tr < min_train and (n_va > 1 or n_te > 1):
                    if n_te >= n_va and n_te > 1:
                        n_te -= 1
                    elif n_va > 1:
                        n_va -= 1
                    n_tr = n_cls - n_va - n_te
                if n_tr < 1:
                    n_tr = 1
                    if n_va >= n_te and n_va > 1:
                        n_va -= 1
                    elif n_te > 1:
                        n_te -= 1
            train_parts.append(cls_idx[:n_tr])
            val_parts.append(cls_idx[n_tr:n_tr + n_va])
            test_parts.append(cls_idx[n_tr + n_va:n_tr + n_va + n_te])
        train_indices = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
        val_indices = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
        test_indices = np.concatenate(test_parts) if test_parts else np.array([], dtype=np.int64)
        rng.shuffle(train_indices)
        rng.shuffle(val_indices)
        rng.shuffle(test_indices)
    else:
        all_indices = np.arange(n_samples)
        if shuffle:
            rng = np.random.default_rng(seed=seed)
            rng.shuffle(all_indices)
        train_indices = all_indices[:n_train]
        val_indices = all_indices[n_train:n_train + n_val]
        test_indices = all_indices[n_train + n_val:]
    
    # 在训练集上计算通道均值/方差（需要先加载数据）
    print("计算训练集统计量...")
    train_volumes = []
    train_densities = []
    
    for idx in train_indices:
        sample_name = valid_samples[idx]
        curves = sound_loader.load_sound_curves(sample_name)
        if curves is not None:
            v = curves['volume']
            if use_log1p_volume:
                v = np.log1p(np.clip(v, 0.0, None))
            train_volumes.append(v)
            train_densities.append(curves['density'])
    
    if len(train_volumes) == 0:
        raise ValueError("训练集为空，无法计算统计量")
    
    # 计算均值和标准差
    all_volumes = np.concatenate(train_volumes)
    all_densities = np.concatenate(train_densities)
    
    channel_mean = np.array([np.mean(all_volumes), np.mean(all_densities)])
    channel_std = np.array([np.std(all_volumes), np.std(all_densities)])
    
    print(f"通道均值: {channel_mean}")
    print(f"通道标准差: {channel_std}")
    
    # 构建数据集
    train_samples = [valid_samples[i] for i in train_indices]
    val_samples = [valid_samples[i] for i in val_indices]
    test_samples = [valid_samples[i] for i in test_indices]
    
    train_labels = valid_labels[train_indices]
    val_labels = valid_labels[val_indices]
    test_labels = valid_labels[test_indices]
    train_condition_ids = valid_condition_ids[train_indices].astype(str)
    val_condition_ids = valid_condition_ids[val_indices].astype(str)
    test_condition_ids = valid_condition_ids[test_indices].astype(str)

    def _build_sample_weights(
        y_train: np.ndarray,
        c_train: np.ndarray,
        y_split: np.ndarray,
        c_split: np.ndarray,
    ) -> np.ndarray:
        if len(y_train) == 0:
            return np.ones(len(y_split), dtype=np.float32)
        n_train = float(len(y_train))
        y_train = y_train.astype(np.int64).reshape(-1)
        c_train = c_train.astype(str).reshape(-1)
        class_vals, class_cnt = np.unique(y_train, return_counts=True)
        cond_vals, cond_cnt = np.unique(c_train, return_counts=True)
        n_cls = max(1, len(class_vals))
        n_cond = max(1, len(cond_vals))
        w_class = {
            int(v): n_train / (n_cls * max(1, int(c)))
            for v, c in zip(class_vals.tolist(), class_cnt.tolist())
        }
        w_cond = {
            str(v): n_train / (n_cond * max(1, int(c)))
            for v, c in zip(cond_vals.tolist(), cond_cnt.tolist())
        }
        out: List[float] = []
        for yi, ci in zip(y_split.astype(np.int64), c_split.astype(str)):
            wc = float(w_class.get(int(yi), 1.0))
            wd = float(w_cond.get(str(ci), 1.0))
            w = float(np.sqrt(wc * wd))
            out.append(float(np.clip(w, 0.5, 3.0)))
        return np.array(out, dtype=np.float32)

    if task == "risk":
        train_weights = _build_sample_weights(
            train_labels, train_condition_ids, train_labels, train_condition_ids
        )
        val_weights = _build_sample_weights(
            train_labels, train_condition_ids, val_labels, val_condition_ids
        )
        test_weights = _build_sample_weights(
            train_labels, train_condition_ids, test_labels, test_condition_ids
        )
        if len(train_weights):
            print(
                f"sample_weight(train) 范围: [{float(train_weights.min()):.3f}, {float(train_weights.max()):.3f}]"
            )
    else:
        train_weights = np.ones(len(train_labels), dtype=np.float32)
        val_weights = np.ones(len(val_labels), dtype=np.float32)
        test_weights = np.ones(len(test_labels), dtype=np.float32)
    
    train_dataset = SoundDataset(
        sound_loader,
        train_samples,
        train_labels,
        train_condition_ids.tolist(),
        train_weights,
        channel_mean,
        channel_std,
        task=task,
        use_log1p_volume=use_log1p_volume,
    )
    val_dataset = SoundDataset(
        sound_loader,
        val_samples,
        val_labels,
        val_condition_ids.tolist(),
        val_weights,
        channel_mean,
        channel_std,
        task=task,
        use_log1p_volume=use_log1p_volume,
    )
    test_dataset = SoundDataset(
        sound_loader,
        test_samples,
        test_labels,
        test_condition_ids.tolist(),
        test_weights,
        channel_mean,
        channel_std,
        task=task,
        use_log1p_volume=use_log1p_volume,
    )
    
    # DataLoader 通用参数（num_workers>0 时保持 worker 进程不退出）
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    
    def collate_fn(batch):
        x_list, y_list, meta_list = zip(*batch)
        x_batch = torch.stack(x_list)
        y_batch = torch.stack(y_list)
        return x_batch, y_batch, list(meta_list)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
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
    
    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")
    
    return train_loader, val_loader, test_loader


__all__ = ["SoundDataset", "get_sound_dataloaders"]
