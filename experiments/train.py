"""
璁?粌鑴氭湰 - 鏀?寔澶氱?浠诲姟鍜屾暟鎹?簮

鏀?寔鐨勪换鍔★細
- hi: 鍋ュ悍鎸囨暟鍥炲綊
- risk: 椋庨櫓棰勬祴浜屽垎绫?
- arcface: ArcFace 鍒嗙被锛堥渶瑕佹爣绛撅級

鏀?寔鐨勬暟鎹?簮锛?
- cwru: CWRU 澶勭悊鍚庣殑 npy 鏁版嵁
- sound: 鏈?湴 xlsx 鏂囦欢
- sound_api: 浠?API 鑾峰彇
- sound_api_cache: 浠?NPZ 缂撳瓨鍔犺浇锛堟柊澧烇級
"""
import os
import sys
import argparse
import csv
import hashlib
import json
import random
from datetime import datetime
from typing import Tuple, Dict, List, Optional, Any
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# 纭?繚椤圭洰鏍圭洰褰曞湪 sys.path 涓?
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dl.data_loader import (
    get_dataloaders,
    get_cwru_multi_dataloaders,
    get_sound_api_cache_dataloaders,
)
from dl.sound_data_loader import get_sound_dataloaders
from dl.sound_api_data_loader import get_sound_api_dataloaders
from dl.model import build_backbone
from dl.loss import ArcMarginProduct

# 绫诲埆 id 鈫?鍙??鍚嶏紙涓?CWRU/椤圭洰绾﹀畾涓?鑷达級锛岃瘎浼?鎺ㄧ悊鏃惰緭鍑虹敤
CLASS_ID_TO_NAME = {0: "Normal", 1: "B", 2: "IR", 3: "OR"}


class RegressionHead(nn.Module):
    """鍥炲綊澶达細杈撳嚭鍗曚釜鏍囬噺"""
    def __init__(self, in_features: int = 512, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(in_features, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)  # (B,)


class BinaryClassificationHead(nn.Module):
    """浜屽垎绫诲ご锛氳緭鍑哄崟涓?logit"""
    def __init__(self, in_features: int = 512, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(in_features, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        return self.fc(x).squeeze(-1)  # (B,)


class MultiTaskHead(nn.Module):
    """鍏变韩楠ㄥ共鐨勫?澶磋緭鍑猴細risk/fault/condition"""

    def __init__(
        self,
        in_features: int = 512,
        n_fault_classes: int = 4,
        n_condition_classes: int = 4,
        use_condition_head: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.risk_fc = nn.Linear(in_features, 1)
        self.fault_fc = nn.Linear(in_features, n_fault_classes)
        self.use_condition_head = bool(use_condition_head)
        self.condition_fc = nn.Linear(in_features, n_condition_classes) if self.use_condition_head else None

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.dropout(x)
        out: Dict[str, torch.Tensor] = {
            "risk": self.risk_fc(z).squeeze(-1),
            "fault": self.fault_fc(z),
        }
        if self.condition_fc is not None:
            out["condition"] = self.condition_fc(z)
        return out


def train_one_epoch_arcface(
    backbone: nn.Module,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    scaler: Optional["torch.amp.GradScaler"] = None,
) -> Tuple[float, float]:
    """ArcFace 璁?粌锛堝彲閫?AMP锛?"""
    backbone.train()
    head.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in tqdm(dataloader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                features = backbone(x)
                logits = head(features, y)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            features = backbone(x)
            logits = head(features, y)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_one_epoch_regression(
    backbone: nn.Module,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    scaler: Optional["torch.amp.GradScaler"] = None,
) -> Tuple[float, float]:
    """鍥炲綊璁?粌锛圚I锛屽彲閫?AMP锛?"""
    backbone.train()
    head.train()

    running_loss = 0.0
    total = 0

    for batch in tqdm(dataloader, desc="Train", leave=False):
        if len(batch) == 3:
            x, y, meta = batch
        else:
            x, y = batch
            meta = None
        
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                features = backbone(x)
                pred = head(features)
                loss = criterion(pred, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            features = backbone(x)
            pred = head(features)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * x.size(0)
        total += x.size(0)

    epoch_loss = running_loss / total
    return epoch_loss, 0.0  # 鍥炲綊浠诲姟娌℃湁鍑嗙‘鐜?


def train_one_epoch_binary(
    backbone: nn.Module,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    scaler: Optional["torch.amp.GradScaler"] = None,
) -> Tuple[float, float]:
    """浜屽垎绫昏?缁冿紙Risk锛屽彲閫?AMP锛?"""
    backbone.train()
    head.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Train", leave=False):
        if len(batch) == 3:
            x, y, meta = batch
        else:
            x, y = batch
            meta = None
        
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()

        optimizer.zero_grad()
        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                features = backbone(x)
                logits = head(features)
                raw_loss = criterion(logits, y)
                if isinstance(raw_loss, torch.Tensor) and raw_loss.ndim > 0:
                    if meta:
                        sw = torch.tensor(
                            [float(m.get("sample_weight", 1.0)) for m in meta],
                            dtype=raw_loss.dtype,
                            device=raw_loss.device,
                        )
                        loss = (raw_loss * sw).mean()
                    else:
                        loss = raw_loss.mean()
                else:
                    loss = raw_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            features = backbone(x)
            logits = head(features)
            raw_loss = criterion(logits, y)
            if isinstance(raw_loss, torch.Tensor) and raw_loss.ndim > 0:
                if meta:
                    sw = torch.tensor(
                        [float(m.get("sample_weight", 1.0)) for m in meta],
                        dtype=raw_loss.dtype,
                        device=raw_loss.device,
                    )
                    loss = (raw_loss * sw).mean()
                else:
                    loss = raw_loss.mean()
            else:
                loss = raw_loss
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == y).sum().item()
        total += x.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_one_epoch_multi(
    backbone: nn.Module,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fns: Dict[str, nn.Module],
    loss_weights: Dict[str, float],
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    scaler: Optional["torch.amp.GradScaler"] = None,
    fault_consistency_w: float = 0.0,
    fault_agg_mode: str = "window",
) -> Tuple[float, Dict[str, float]]:
    backbone.train()
    head.train()

    running_total = 0.0
    running_risk = 0.0
    running_fault = 0.0
    running_condition = 0.0
    n = 0

    risk_correct = 0
    fault_correct = 0
    condition_correct = 0
    condition_enabled_steps = 0

    def reduce_loss(raw_loss: torch.Tensor, meta_batch: List[Dict[str, Any]], weight_key: str) -> torch.Tensor:
        if not isinstance(raw_loss, torch.Tensor) or raw_loss.ndim == 0:
            return raw_loss
        if meta_batch:
            weights = torch.tensor(
                [float(m.get(weight_key, 1.0)) for m in meta_batch],
                dtype=raw_loss.dtype,
                device=raw_loss.device,
            )
            return (raw_loss * weights).mean()
        return raw_loss.mean()

    def fault_consistency_loss(logits: torch.Tensor, meta_batch: List[Dict[str, Any]]) -> torch.Tensor:
        if fault_consistency_w <= 0.0 or logits.ndim != 2 or len(meta_batch) <= 1:
            return logits.new_zeros(())
        probs = torch.softmax(logits, dim=1)
        group_to_indices: Dict[str, List[int]] = {}
        for i, m in enumerate(meta_batch):
            fid = str(m.get("relative_path") or m.get("sample_id", i))
            group_to_indices.setdefault(fid, []).append(i)
        losses: List[torch.Tensor] = []
        for idxs in group_to_indices.values():
            if len(idxs) < 2:
                continue
            idx_tensor = torch.tensor(idxs, dtype=torch.long, device=probs.device)
            group_probs = probs.index_select(0, idx_tensor)
            center = group_probs.mean(dim=0, keepdim=True).detach()
            losses.append(torch.mean((group_probs - center) ** 2))
        if not losses:
            return logits.new_zeros(())
        return torch.stack(losses).mean()

    for x, targets, meta in tqdm(dataloader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y_risk = targets["risk"].to(device, non_blocking=True).float()
        y_fault = targets["fault"].to(device, non_blocking=True).long()
        y_cond = targets["condition"].to(device, non_blocking=True).long() if "condition" in targets else None
        bs = x.size(0)

        optimizer.zero_grad()
        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                feats = backbone(x)
                out = head(feats)
                raw_risk = loss_fns["risk"](out["risk"], y_risk)
                loss_risk = reduce_loss(raw_risk, meta, "sample_weight")
                if fault_agg_mode == "file_chunk":
                    agg_fault_logits, agg_fault_targets, agg_fault_weights = aggregate_multiclass_logits_torch(
                        logits=out["fault"],
                        targets=y_fault,
                        meta=meta,
                        group_key="relative_path",
                        weight_key="fault_subgroup_weight",
                    )
                    raw_fault = loss_fns["fault"](agg_fault_logits, agg_fault_targets)
                    if agg_fault_weights is not None and raw_fault.ndim > 0:
                        loss_fault = (raw_fault * agg_fault_weights).mean()
                    else:
                        loss_fault = raw_fault.mean() if raw_fault.ndim > 0 else raw_fault
                else:
                    raw_fault = loss_fns["fault"](out["fault"], y_fault)
                    loss_fault = reduce_loss(raw_fault, meta, "fault_subgroup_weight")
                cond_enabled = (
                    y_cond is not None
                    and out.get("condition") is not None
                    and loss_fns.get("condition") is not None
                    and float(loss_weights.get("condition", 0.0)) > 0.0
                )
                if cond_enabled:
                    loss_cond = loss_fns["condition"](out["condition"], y_cond)
                    condition_enabled_steps += 1
                else:
                    loss_cond = out["fault"].new_zeros(())
                loss_consistency = fault_consistency_loss(out["fault"], meta)
                loss = (
                    float(loss_weights["risk"]) * loss_risk
                    + float(loss_weights["fault"]) * loss_fault
                    + float(loss_weights["condition"]) * loss_cond
                    + float(fault_consistency_w) * loss_consistency
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            feats = backbone(x)
            out = head(feats)
            raw_risk = loss_fns["risk"](out["risk"], y_risk)
            loss_risk = reduce_loss(raw_risk, meta, "sample_weight")
            if fault_agg_mode == "file_chunk":
                agg_fault_logits, agg_fault_targets, agg_fault_weights = aggregate_multiclass_logits_torch(
                    logits=out["fault"],
                    targets=y_fault,
                    meta=meta,
                    group_key="relative_path",
                    weight_key="fault_subgroup_weight",
                )
                raw_fault = loss_fns["fault"](agg_fault_logits, agg_fault_targets)
                if agg_fault_weights is not None and raw_fault.ndim > 0:
                    loss_fault = (raw_fault * agg_fault_weights).mean()
                else:
                    loss_fault = raw_fault.mean() if raw_fault.ndim > 0 else raw_fault
            else:
                raw_fault = loss_fns["fault"](out["fault"], y_fault)
                loss_fault = reduce_loss(raw_fault, meta, "fault_subgroup_weight")
            cond_enabled = (
                y_cond is not None
                and out.get("condition") is not None
                and loss_fns.get("condition") is not None
                and float(loss_weights.get("condition", 0.0)) > 0.0
            )
            if cond_enabled:
                loss_cond = loss_fns["condition"](out["condition"], y_cond)
                condition_enabled_steps += 1
            else:
                loss_cond = out["fault"].new_zeros(())
            loss_consistency = fault_consistency_loss(out["fault"], meta)
            loss = (
                float(loss_weights["risk"]) * loss_risk
                + float(loss_weights["fault"]) * loss_fault
                + float(loss_weights["condition"]) * loss_cond
                + float(fault_consistency_w) * loss_consistency
            )
            loss.backward()
            optimizer.step()

        running_total += float(loss.item()) * bs
        running_risk += float(loss_risk.item()) * bs
        running_fault += float(loss_fault.item()) * bs
        running_condition += float(loss_cond.item()) * bs
        n += bs

        risk_pred = (torch.sigmoid(out["risk"]) > 0.5).long()
        risk_correct += int((risk_pred == y_risk.long()).sum().item())
        fault_pred = torch.argmax(out["fault"], dim=1)
        fault_correct += int((fault_pred == y_fault).sum().item())
        if cond_enabled:
            cond_pred = torch.argmax(out["condition"], dim=1)
            condition_correct += int((cond_pred == y_cond).sum().item())

    if n == 0:
        return 0.0, {"risk_acc": 0.0, "fault_acc": 0.0, "condition_acc": 0.0}
    metrics = {
        "risk_acc": risk_correct / n,
        "fault_acc": fault_correct / n,
        "condition_acc": (condition_correct / n) if condition_enabled_steps > 0 else 0.0,
        "loss_risk": running_risk / n,
        "loss_fault": running_fault / n,
        "loss_condition": (running_condition / n) if condition_enabled_steps > 0 else 0.0,
        "condition_enabled": 1.0 if condition_enabled_steps > 0 else 0.0,
    }
    return running_total / n, metrics


def evaluate_arcface(
    backbone: nn.Module,
    head: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """ArcFace 璇勪及"""
    backbone.eval()
    head.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    torch.set_grad_enabled(False)
    for x, y in tqdm(dataloader, desc="Val", leave=False):
        x = x.to(device)
        y = y.to(device)

        features = backbone(x)
        logits = head(features, y)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    torch.set_grad_enabled(True)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate_regression(
    backbone: nn.Module,
    head: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray, List]:
    """鍥炲綊璇勪及锛圚I锛? 杩斿洖棰勬祴鍊煎拰鐪熷疄鍊肩敤浜庣粯鍥?"""
    backbone.eval()
    head.eval()

    running_loss = 0.0
    total = 0
    all_preds = []
    all_targets = []
    all_meta = []

    torch.set_grad_enabled(False)
    for batch in tqdm(dataloader, desc="Val", leave=False):
        if len(batch) == 3:
            x, y, meta = batch
        else:
            x, y = batch
            meta = None
        
        x = x.to(device)
        y = y.to(device)

        features = backbone(x)
        pred = head(features)
        loss = criterion(pred, y)

        running_loss += loss.item() * x.size(0)
        total += x.size(0)
        
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y.cpu().numpy())
        if meta:
            all_meta.extend(meta)
    torch.set_grad_enabled(True)

    epoch_loss = running_loss / total
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    
    # 璁＄畻 MAE 鍜?RMSE
    mae = np.mean(np.abs(preds - targets))
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    
    return epoch_loss, mae, preds, targets, all_meta


def evaluate_binary(
    backbone: nn.Module,
    head: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Tuple[float, float, np.ndarray, np.ndarray, List]:
    """浜屽垎绫昏瘎浼帮紙Risk锛? 杩斿洖棰勬祴鍊煎拰鐪熷疄鍊肩敤浜庤?绠?AUC"""
    backbone.eval()
    head.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_meta = []

    torch.set_grad_enabled(False)
    for batch in tqdm(dataloader, desc="Val", leave=False):
        if len(batch) == 3:
            x, y, meta = batch
        else:
            x, y = batch
            meta = None
        
        x = x.to(device)
        y = y.to(device).float()

        features = backbone(x)
        logits = head(features)
        raw_loss = criterion(logits, y)
        if isinstance(raw_loss, torch.Tensor) and raw_loss.ndim > 0:
            if meta:
                sw = torch.tensor(
                    [float(m.get("sample_weight", 1.0)) for m in meta],
                    dtype=raw_loss.dtype,
                    device=raw_loss.device,
                )
                loss = (raw_loss * sw).mean()
            else:
                loss = raw_loss.mean()
        else:
            loss = raw_loss

        running_loss += loss.item() * x.size(0)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        correct += (preds == y).sum().item()
        total += x.size(0)
        
        all_preds.append(probs.cpu().numpy())
        all_targets.append(y.cpu().numpy())
        if meta:
            all_meta.extend(meta)
    torch.set_grad_enabled(True)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    
    # 璁＄畻 AUC锛堥渶瑕?sklearn锛?
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        auc = roc_auc_score(targets, preds)
        pr_auc = average_precision_score(targets, preds)
    except ImportError:
        auc = 0.0
        pr_auc = 0.0
    
    return epoch_loss, epoch_acc, preds, targets, all_meta, auc, pr_auc


def evaluate_multi(
    backbone: nn.Module,
    head: nn.Module,
    loss_fns: Dict[str, nn.Module],
    loss_weights: Dict[str, float],
    dataloader: DataLoader,
    device: torch.device,
    risk_threshold: float = 0.5,
    fault_agg_mode: str = "window",
) -> Dict[str, Any]:
    backbone.eval()
    head.eval()

    running_total = 0.0
    running_risk = 0.0
    running_fault = 0.0
    running_condition = 0.0
    n = 0

    risk_probs_all: List[np.ndarray] = []
    risk_targets_all: List[np.ndarray] = []
    fault_logits_all: List[np.ndarray] = []
    fault_targets_all: List[np.ndarray] = []
    cond_logits_all: List[np.ndarray] = []
    cond_targets_all: List[np.ndarray] = []
    meta_all: List[Dict[str, Any]] = []
    condition_enabled_steps = 0

    def reduce_loss(raw_loss: torch.Tensor, meta_batch: List[Dict[str, Any]], weight_key: str) -> torch.Tensor:
        if not isinstance(raw_loss, torch.Tensor) or raw_loss.ndim == 0:
            return raw_loss
        if meta_batch:
            weights = torch.tensor(
                [float(m.get(weight_key, 1.0)) for m in meta_batch],
                dtype=raw_loss.dtype,
                device=raw_loss.device,
            )
            return (raw_loss * weights).mean()
        return raw_loss.mean()

    with torch.no_grad():
        for x, targets, meta in tqdm(dataloader, desc="Val", leave=False):
            x = x.to(device)
            y_risk = targets["risk"].to(device).float()
            y_fault = targets["fault"].to(device).long()
            y_cond = targets["condition"].to(device).long() if "condition" in targets else None
            bs = x.size(0)

            feats = backbone(x)
            out = head(feats)

            raw_risk = loss_fns["risk"](out["risk"], y_risk)
            loss_risk = reduce_loss(raw_risk, meta, "sample_weight")
            if fault_agg_mode == "file_chunk":
                agg_fault_logits, agg_fault_targets, agg_fault_weights = aggregate_multiclass_logits_torch(
                    logits=out["fault"],
                    targets=y_fault,
                    meta=meta,
                    group_key="relative_path",
                    weight_key="fault_subgroup_weight",
                )
                raw_fault = loss_fns["fault"](agg_fault_logits, agg_fault_targets)
                if agg_fault_weights is not None and raw_fault.ndim > 0:
                    loss_fault = (raw_fault * agg_fault_weights).mean()
                else:
                    loss_fault = raw_fault.mean() if raw_fault.ndim > 0 else raw_fault
            else:
                raw_fault = loss_fns["fault"](out["fault"], y_fault)
                loss_fault = reduce_loss(raw_fault, meta, "fault_subgroup_weight")
            cond_enabled = (
                y_cond is not None
                and out.get("condition") is not None
                and loss_fns.get("condition") is not None
                and float(loss_weights.get("condition", 0.0)) > 0.0
            )
            if cond_enabled:
                loss_cond = loss_fns["condition"](out["condition"], y_cond)
                condition_enabled_steps += 1
            else:
                loss_cond = out["fault"].new_zeros(())
            loss = (
                float(loss_weights["risk"]) * loss_risk
                + float(loss_weights["fault"]) * loss_fault
                + float(loss_weights["condition"]) * loss_cond
            )

            running_total += float(loss.item()) * bs
            running_risk += float(loss_risk.item()) * bs
            running_fault += float(loss_fault.item()) * bs
            running_condition += float(loss_cond.item()) * bs
            n += bs

            risk_probs_all.append(torch.sigmoid(out["risk"]).cpu().numpy())
            risk_targets_all.append(y_risk.cpu().numpy())
            fault_logits_all.append(out["fault"].cpu().numpy())
            fault_targets_all.append(y_fault.cpu().numpy())
            if cond_enabled:
                cond_logits_all.append(out["condition"].cpu().numpy())
                cond_targets_all.append(y_cond.cpu().numpy())
            meta_all.extend(list(meta))

    if n == 0:
        return {
            "loss": 0.0,
            "loss_risk": 0.0,
            "loss_fault": 0.0,
            "loss_condition": 0.0,
            "risk_probs": np.array([], dtype=np.float32),
            "risk_targets": np.array([], dtype=np.float32),
            "fault_logits": np.zeros((0, 4), dtype=np.float32),
            "fault_targets": np.array([], dtype=np.int64),
            "condition_logits": np.zeros((0, 1), dtype=np.float32),
            "condition_targets": np.array([], dtype=np.int64),
            "meta": [],
            "condition_enabled": False,
        }

    return {
        "loss": running_total / n,
        "loss_risk": running_risk / n,
        "loss_fault": running_fault / n,
        "loss_condition": (running_condition / n) if condition_enabled_steps > 0 else 0.0,
        "risk_probs": np.concatenate(risk_probs_all),
        "risk_targets": np.concatenate(risk_targets_all),
        "fault_logits": np.concatenate(fault_logits_all),
        "fault_targets": np.concatenate(fault_targets_all),
        "condition_logits": np.concatenate(cond_logits_all) if cond_logits_all else np.zeros((0, 1), dtype=np.float32),
        "condition_targets": np.concatenate(cond_targets_all) if cond_targets_all else np.array([], dtype=np.int64),
        "meta": meta_all,
        "risk_threshold": float(risk_threshold),
        "condition_enabled": condition_enabled_steps > 0,
    }


def compute_binary_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    pred_prob = np.asarray(preds).reshape(-1)
    tgt = np.asarray(targets).reshape(-1).astype(np.int64)
    pred_label = (pred_prob > threshold).astype(np.int64)
    out["acc"] = float(np.mean(pred_label == tgt))
    try:
        from sklearn.metrics import (
            roc_auc_score,
            average_precision_score,
            balanced_accuracy_score,
            f1_score,
            recall_score,
        )
        if np.unique(tgt).size >= 2:
            out["auc"] = float(roc_auc_score(tgt, pred_prob))
            out["pr_auc"] = float(average_precision_score(tgt, pred_prob))
            out["balanced_acc"] = float(balanced_accuracy_score(tgt, pred_label))
            out["f1"] = float(f1_score(tgt, pred_label, zero_division=0))
            out["normal_recall"] = float(recall_score(tgt, pred_label, pos_label=0, zero_division=0))
        else:
            out["auc"] = 0.0
            out["pr_auc"] = 0.0
            out["balanced_acc"] = 0.0
            out["f1"] = 0.0
            out["normal_recall"] = 0.0
    except Exception:
        out["auc"] = 0.0
        out["pr_auc"] = 0.0
        out["balanced_acc"] = 0.0
        out["f1"] = 0.0
        out["normal_recall"] = 0.0
    return out


def aggregate_multiclass_logits_torch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    meta: Optional[List[Dict[str, Any]]],
    group_key: str = "relative_path",
    weight_key: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if logits.ndim != 2 or logits.size(0) == 0:
        empty_w = None if weight_key is None else logits.new_zeros((0,))
        return logits, targets, empty_w
    if not meta:
        empty_w = None if weight_key is None else logits.new_ones((logits.size(0),))
        return logits, targets, empty_w

    group_to_indices: Dict[str, List[int]] = {}
    for i, m in enumerate(meta):
        group_id = m.get(group_key) or m.get("sample_id", i)
        group_to_indices.setdefault(str(group_id), []).append(i)

    agg_logits: List[torch.Tensor] = []
    agg_targets: List[torch.Tensor] = []
    agg_weights: List[torch.Tensor] = []
    for indices in group_to_indices.values():
        idx_tensor = torch.tensor(indices, dtype=torch.long, device=logits.device)
        group_logits = logits.index_select(0, idx_tensor).mean(dim=0)
        group_targets = targets.index_select(0, idx_tensor)
        agg_logits.append(group_logits)
        agg_targets.append(group_targets[0])
        if weight_key is not None:
            values = [
                float(meta[i].get(weight_key, 1.0))
                for i in indices
            ]
            agg_weights.append(
                torch.tensor(
                    float(np.mean(values)),
                    dtype=logits.dtype,
                    device=logits.device,
                )
            )

    out_logits = torch.stack(agg_logits, dim=0)
    out_targets = torch.stack(agg_targets, dim=0).long()
    out_weights = torch.stack(agg_weights, dim=0) if weight_key is not None else None
    return out_logits, out_targets, out_weights


def aggregate_multiclass_logits_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    meta: Optional[List[Dict[str, Any]]],
    group_key: str = "relative_path",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    logits_arr = np.asarray(logits)
    targets_arr = np.asarray(targets).reshape(-1).astype(np.int64)
    if logits_arr.ndim == 1:
        logits_arr = logits_arr.reshape(-1, 1)
    n = min(int(logits_arr.shape[0]), int(targets_arr.shape[0]))
    if n <= 0:
        return np.zeros((0, 1), dtype=np.float32), np.array([], dtype=np.int64), []
    logits_arr = logits_arr[:n]
    targets_arr = targets_arr[:n]
    if not meta:
        return logits_arr, targets_arr, [str(i) for i in range(n)]

    group_to_indices: Dict[str, List[int]] = {}
    for i in range(n):
        m = meta[i] if i < len(meta) else {}
        group_id = m.get(group_key) or m.get("sample_id", i)
        group_to_indices.setdefault(str(group_id), []).append(i)

    agg_logits: List[np.ndarray] = []
    agg_targets: List[int] = []
    group_ids: List[str] = []
    for group_id, indices in group_to_indices.items():
        agg_logits.append(logits_arr[np.asarray(indices, dtype=np.int64)].mean(axis=0))
        agg_targets.append(int(targets_arr[int(indices[0])]))
        group_ids.append(group_id)
    return (
        np.asarray(agg_logits, dtype=np.float32),
        np.asarray(agg_targets, dtype=np.int64),
        group_ids,
    )


def compute_fault_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    meta: Optional[List[Dict[str, Any]]],
    fault_agg_mode: str = "window",
) -> Dict[str, Any]:
    if fault_agg_mode == "file_chunk":
        agg_logits, agg_targets, group_ids = aggregate_multiclass_logits_numpy(
            logits=logits,
            targets=targets,
            meta=meta,
            group_key="relative_path",
        )
        metrics = compute_multiclass_metrics(agg_logits, agg_targets)
        metrics["eval_level"] = "file"
        metrics["n_eval_groups"] = len(group_ids)
        return metrics
    metrics = compute_multiclass_metrics(logits, targets)
    metrics["eval_level"] = "window"
    metrics["n_eval_groups"] = int(np.asarray(targets).reshape(-1).shape[0])
    return metrics


def compute_multiclass_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    y_true = np.asarray(targets).reshape(-1).astype(np.int64)
    logits_arr = np.asarray(logits)
    if logits_arr.size == 0 or y_true.size == 0:
        return {
            "acc": 0.0,
            "macro_f1": 0.0,
            "labels": [],
            "confusion_matrix": [],
        }
    if logits_arr.ndim == 1:
        logits_arr = logits_arr.reshape(-1, 1)
    n = min(int(logits_arr.shape[0]), int(y_true.shape[0]))
    if n <= 0:
        return {
            "acc": 0.0,
            "macro_f1": 0.0,
            "labels": [],
            "confusion_matrix": [],
        }
    logits_arr = logits_arr[:n]
    y_true = y_true[:n]
    y_pred = np.argmax(logits_arr, axis=1).astype(np.int64)
    out["acc"] = float(np.mean(y_pred == y_true))
    try:
        from sklearn.metrics import f1_score, confusion_matrix

        out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist()) if y_true.size > 0 else [0]
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        out["labels"] = labels
        out["confusion_matrix"] = cm.tolist()
    except Exception:
        out["macro_f1"] = 0.0
        out["labels"] = []
        out["confusion_matrix"] = []
    return out


def save_multiclass_metrics_csv(
    csv_path: Path,
    metrics: Dict[str, Any],
) -> None:
    rows: Dict[str, Any] = {
        "acc": metrics.get("acc", 0.0),
        "macro_f1": metrics.get("macro_f1", 0.0),
        "eval_level": metrics.get("eval_level", "window"),
        "n_eval_groups": metrics.get("n_eval_groups", 0),
        "labels": json.dumps(metrics.get("labels", []), ensure_ascii=False),
        "confusion_matrix": json.dumps(metrics.get("confusion_matrix", []), ensure_ascii=False),
    }
    save_metrics_csv(csv_path, rows)


def resolve_multi_condition_eval_mode(args: argparse.Namespace) -> str:
    if (
        args.task == "multi"
        and args.data_source == "cwru"
        and args.split_mode == "leave_one_condition_out"
    ):
        return "open_set_auxiliary"
    return "closed_set"


def build_multi_summary_metrics(
    test_loss: float,
    risk_metrics: Dict[str, Any],
    fault_metrics: Dict[str, Any],
    condition_metrics: Dict[str, Any],
    condition_eval_mode: str,
    condition_enabled: bool = False,
) -> Dict[str, Any]:
    out = {
        "test_loss": float(test_loss),
        "risk_auc": risk_metrics.get("auc", 0.0),
        "risk_pr_auc": risk_metrics.get("pr_auc", 0.0),
        "risk_balanced_acc": risk_metrics.get("balanced_acc", 0.0),
        "risk_normal_recall": risk_metrics.get("normal_recall", 0.0),
        "fault_acc": fault_metrics.get("acc", 0.0),
        "fault_macro_f1": fault_metrics.get("macro_f1", 0.0),
        "fault_eval_level": fault_metrics.get("eval_level", "window"),
        "fault_n_eval_groups": fault_metrics.get("n_eval_groups", 0),
    }
    if condition_enabled:
        out.update(
            {
                "condition_acc": condition_metrics.get("acc", 0.0),
                "condition_macro_f1": condition_metrics.get("macro_f1", 0.0),
                "condition_eval_mode": condition_eval_mode,
                "condition_eval_supported": 1.0 if condition_eval_mode == "closed_set" else 0.0,
            }
        )
    return out


def apply_risk_direction(probs: np.ndarray, direction: str) -> np.ndarray:
    """鏂瑰悜鏍″噯锛歯ormal=鍘熷垎鏁帮紝inverted=1-p銆?"""
    p = np.asarray(probs).reshape(-1).astype(np.float64)
    if str(direction).lower() in ("inverted", "inverse", "neg", "reverse", "-1"):
        return 1.0 - p
    return p


def calibrate_risk_postprocess(
    targets: np.ndarray,
    probs: np.ndarray,
    default_threshold: float = 0.5,
    allow_invert: bool = True,
    tune_threshold: bool = True,
    metric: str = "balanced_acc",
) -> Dict[str, float]:
    """
    鍦ㄩ獙璇侀泦鑱斿悎鏍″噯 score direction + threshold銆?
    metric: balanced_acc / f1
    """
    y = np.asarray(targets).reshape(-1).astype(np.int64)
    p = np.asarray(probs).reshape(-1).astype(np.float64)

    if y.size == 0:
        return {"direction": "normal", "threshold": float(default_threshold), "score": 0.0}

    directions = ["normal", "inverted"] if allow_invert else ["normal"]
    if tune_threshold:
        threshold_grid = np.linspace(0.01, 0.99, 99)
    else:
        threshold_grid = np.array([float(default_threshold)], dtype=np.float64)

    best = {
        "direction": "normal",
        "threshold": float(default_threshold),
        "score": -1.0,
        "auc": -1.0,
    }

    for direction in directions:
        s = apply_risk_direction(p, direction)
        dir_auc = float(compute_binary_metrics(s, y, threshold=0.5).get("auc", 0.0))
        for th in threshold_grid:
            m = compute_binary_metrics(s, y, threshold=float(th))
            score = float(m.get("f1", 0.0)) if metric == "f1" else float(m.get("balanced_acc", 0.0))
            if (score > best["score"]) or (
                abs(score - best["score"]) <= 1e-12 and dir_auc > best["auc"]
            ):
                best = {
                    "direction": direction,
                    "threshold": float(th),
                    "score": score,
                    "auc": dir_auc,
                }

    return best


def calibrate_binary_threshold(
    targets: np.ndarray,
    probs: np.ndarray,
    default_threshold: float = 0.5,
) -> float:
    """鍦ㄩ獙璇侀泦涓婃寜 F1 鏈?澶у寲閫夋嫨闃堝?笺??"""
    try:
        from sklearn.metrics import precision_recall_curve
        p, r, thresholds = precision_recall_curve(targets, probs)
        if thresholds is None or len(thresholds) == 0:
            return default_threshold
        f1 = (2 * p[:-1] * r[:-1]) / np.clip(p[:-1] + r[:-1], 1e-8, None)
        best_idx = int(np.nanargmax(f1))
        th = float(thresholds[best_idx])
        return max(0.01, min(0.99, th))
    except Exception:
        return default_threshold


def plot_hi_predictions(preds: np.ndarray, targets: np.ndarray, meta: List, output_dir: str):
    """缁樺埗 HI 棰勬祴鏇茬嚎锛堟寜 bearing 鍒嗙粍锛?"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 鎸?bearing_id 鍒嗙粍
    bearing_groups = {}
    for i, m in enumerate(meta):
        bearing_id = m['bearing_id']
        if bearing_id not in bearing_groups:
            bearing_groups[bearing_id] = {'t': [], 'pred': [], 'target': []}
        bearing_groups[bearing_id]['t'].append(m['t'])
        bearing_groups[bearing_id]['pred'].append(preds[i])
        bearing_groups[bearing_id]['target'].append(targets[i])
    
    # 涓烘瘡涓?bearing 缁樺浘
    for bearing_id, data in bearing_groups.items():
        # 鎸?t 鎺掑簭
        indices = np.argsort(data['t'])
        t_sorted = np.array(data['t'])[indices]
        pred_sorted = np.array(data['pred'])[indices]
        target_sorted = np.array(data['target'])[indices]
        
        plt.figure(figsize=(10, 6))
        plt.plot(t_sorted, target_sorted, 'o-', label='target', alpha=0.7)
        plt.plot(t_sorted, pred_sorted, 's-', label='prediction', alpha=0.7)
        plt.xlabel('鏃堕棿 t')
        plt.ylabel('鍋ュ悍鎸囨暟 HI')
        plt.title(f'Bearing {bearing_id} - 鍋ュ悍鎸囨暟棰勬祴')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / f'hi_bearing_{bearing_id}.png', dpi=150)
        plt.close()


def plot_risk_predictions(preds: np.ndarray, targets: np.ndarray, meta: List, output_dir: str):
    """缁樺埗椋庨櫓棰勬祴鏇茬嚎锛堟寜 bearing 鍒嗙粍锛?"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 鎸?bearing_id 鍒嗙粍
    bearing_groups = {}
    for i, m in enumerate(meta):
        bearing_id = m['bearing_id']
        if bearing_id not in bearing_groups:
            bearing_groups[bearing_id] = {'t': [], 'pred': [], 'target': []}
        bearing_groups[bearing_id]['t'].append(m['t'])
        bearing_groups[bearing_id]['pred'].append(preds[i])
        bearing_groups[bearing_id]['target'].append(targets[i])
    
    # 涓烘瘡涓?bearing 缁樺浘
    for bearing_id, data in bearing_groups.items():
        # 鎸?t 鎺掑簭
        indices = np.argsort(data['t'])
        t_sorted = np.array(data['t'])[indices]
        pred_sorted = np.array(data['pred'])[indices]
        target_sorted = np.array(data['target'])[indices]
        
        plt.figure(figsize=(10, 6))
        plt.plot(t_sorted, target_sorted, 'o-', label='鐪熷疄鏍囩?', alpha=0.7)
        plt.plot(t_sorted, pred_sorted, 's-', label='棰勬祴姒傜巼', alpha=0.7)
        plt.axhline(y=0.5, color='r', linestyle='--', label='闃堝??0.5', alpha=0.5)
        plt.xlabel('鏃堕棿 t')
        plt.ylabel('椋庨櫓姒傜巼')
        plt.title(f'Bearing {bearing_id} - 椋庨櫓棰勬祴')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / f'risk_bearing_{bearing_id}.png', dpi=150)
        plt.close()


def dump_split_files_for_cwru(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    split_dump_dir: str,
) -> None:
    """瀵煎嚭鍒囧垎绱㈠紩涓庡伐鍐电粺璁★紝渚夸簬澶嶇幇瀹為獙銆?"""
    output_dir = Path(split_dump_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _extract(dataset):
        indices = [int(i) for i in dataset.indices.tolist()]
        condition_counts: Dict[str, int] = {}
        cond_ids = getattr(dataset, "condition_ids", None)
        if cond_ids is not None:
            for idx in indices:
                cid = str(cond_ids[idx])
                condition_counts[cid] = condition_counts.get(cid, 0) + 1
        return indices, condition_counts

    train_indices, train_conditions = _extract(train_loader.dataset)
    val_indices, val_conditions = _extract(val_loader.dataset)
    test_indices, test_conditions = _extract(test_loader.dataset)

    (output_dir / "train_indices.json").write_text(
        json.dumps(train_indices, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "val_indices.json").write_text(
        json.dumps(val_indices, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "test_indices.json").write_text(
        json.dumps(test_indices, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "train_conditions.json").write_text(
        json.dumps(train_conditions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "val_conditions.json").write_text(
        json.dumps(val_conditions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "test_conditions.json").write_text(
        json.dumps(test_conditions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"鍒囧垎鏂囦欢宸插?鍑? {output_dir}")


def dump_split_files_for_sound_cache(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    split_dump_dir: str,
) -> None:
    """瀵煎嚭 sound_api_cache 鐨勬牱鏈?垏鍒嗘枃浠讹紙鍚?爣绛句笌璺?緞锛夛紝渚夸簬澶嶇幇瀹為獙銆?"""
    output_dir = Path(split_dump_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _dump_samples(name: str, dataset) -> None:
        csv_path = output_dir / f"{name}_samples.csv"
        samples = getattr(dataset, "samples", [])
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["bearing_id", "t", "T", "fault_label", "condition_id", "npz_path"])
            for s in samples:
                writer.writerow([
                    s.get("bearing_id", ""),
                    s.get("t", ""),
                    s.get("T", ""),
                    s.get("fault_label", ""),
                    s.get("condition_id", ""),
                    s.get("npz_path", ""),
                ])

    _dump_samples("train", train_loader.dataset)
    _dump_samples("val", val_loader.dataset)
    _dump_samples("test", test_loader.dataset)
    print(f"sound_api_cache 鍒囧垎鏂囦欢宸插?鍑? {output_dir}")


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)


def build_run_name(args: argparse.Namespace) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [ts, args.data_source, args.task]
    if args.task == "risk" and args.horizon is not None:
        parts.append(f"h{args.horizon}")
    if args.data_source == "cwru" and getattr(args, "cwru_input_mode", "raw") != "raw":
        parts.append(str(args.cwru_input_mode))
    if args.data_source == "sound_api_cache":
        idx_tag = "full"
        if args.index_path:
            idx_tag = "small" if "small" in Path(args.index_path).name.lower() else "custom"
        parts.append(f"idx_{idx_tag}")
    return _safe_name("_".join(parts))


def save_run_config(run_dir: Path, args: argparse.Namespace, device: torch.device) -> None:
    cfg = vars(args).copy()
    cfg["resolved_device"] = str(device)
    cfg["created_at"] = datetime.now().isoformat()
    (run_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_metrics_csv(metrics_path: Path, metrics: Dict[str, float]) -> None:
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])


def get_head_checkpoint_name(task: str) -> str:
    if task == "arcface":
        return "arcface_head.pth"
    if task == "multi":
        return "multi_head.pth"
    return f"{task}_head.pth"


def contract_warn(message: str, warnings: Optional[List[str]] = None) -> None:
    text = str(message)
    print(f"[CONTRACT_WARN] {text}")
    if warnings is not None:
        warnings.append(text)


def collect_contract_warnings_from_loaders(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> List[str]:
    merged: List[str] = []
    for loader in (train_loader, val_loader, test_loader):
        dataset = getattr(loader, "dataset", None)
        if dataset is None:
            continue
        ds_warnings = getattr(dataset, "contract_warnings", None)
        if not isinstance(ds_warnings, list):
            continue
        for w in ds_warnings:
            message = str(w).strip()
            if not message:
                continue
            if message not in merged:
                merged.append(message)
    return merged


def resolve_split_mode(args: argparse.Namespace) -> str:
    if args.data_source == "cwru":
        return str(args.split_mode)
    if args.data_source == "sound_api_cache":
        return str(args.sound_split_mode)
    return "default"


def resolve_runtime_metadata(args: argparse.Namespace) -> None:
    feature_spec = str(getattr(args, "feature_spec", "auto") or "auto")
    if feature_spec == "auto":
        if args.data_source == "sound_api_cache":
            feature_spec = "liegroup_v1"
        elif args.data_source == "cwru":
            if args.cwru_input_mode == "raw":
                feature_spec = "raw_legacy"
            elif args.cwru_input_mode == "raw_harmonic":
                feature_spec = "raw_harmonic_legacy"
            else:
                feature_spec = "liegroup_v1"
        else:
            feature_spec = "raw_legacy"

    run_role = str(getattr(args, "run_role", "auto") or "auto")
    if run_role == "auto":
        if args.task == "multi" and args.init_checkpoint_dir:
            run_role = "stageB_transfer"
        elif args.data_source == "sound_api_cache" and args.task in ("hi", "risk", "arcface"):
            run_role = "stageA_pretrain"
        else:
            run_role = "baseline"

    acceptance_gate = str(getattr(args, "acceptance_gate", "auto") or "auto")
    if acceptance_gate == "auto":
        if run_role == "stageA_pretrain":
            acceptance_gate = "gate_a_product"
        elif args.task == "multi":
            acceptance_gate = "gate_b_diagnosis"
        elif args.data_source == "sound_api_cache":
            acceptance_gate = "gate_a_product"
        else:
            acceptance_gate = "gate_b_diagnosis"

    args.feature_spec = feature_spec
    args.run_role = run_role
    args.acceptance_gate = acceptance_gate


def validate_runtime_profile_args(args: argparse.Namespace) -> None:
    if args.task == "multi" and args.data_source != "cwru":
        raise ValueError("task=multi 当前仅支持 CWRU，请使用 --data_source cwru")
    if args.data_source == "sound_api_cache" and args.task == "multi":
        raise ValueError("sound_api_cache + multi 仍禁止，产品主线中它只承担 StageA 预训练/检测泛化。")
    if args.run_role == "stageA_pretrain" and args.task == "multi":
        raise ValueError("run_role=stageA_pretrain 禁止 task=multi。")
    if args.run_role == "stageB_transfer":
        if args.task != "multi":
            raise ValueError("run_role=stageB_transfer 只允许 task=multi。")
        if args.data_source != "cwru":
            raise ValueError("run_role=stageB_transfer 目前只允许 CWRU 诊断集。")
        if not args.init_checkpoint_dir:
            raise ValueError("run_role=stageB_transfer 需要 --init_checkpoint_dir。")
        if str(args.init_mode) != "backbone_only":
            raise ValueError("正式 StageB transfer 只允许 --init_mode backbone_only。")
    if args.feature_spec == "liegroup_v1":
        if args.data_source == "cwru" and args.cwru_input_mode in ("raw", "raw_harmonic"):
            raise ValueError(
                "feature_spec=liegroup_v1 时，CWRU 正式 profile 禁止 raw/raw_harmonic；请改用 --cwru_input_mode as_is。"
            )
    elif args.feature_spec == "raw_legacy":
        if args.data_source != "cwru" or args.cwru_input_mode != "raw":
            raise ValueError("feature_spec=raw_legacy 只允许 CWRU + --cwru_input_mode raw。")
    elif args.feature_spec == "raw_harmonic_legacy":
        if args.data_source != "cwru" or args.cwru_input_mode != "raw_harmonic":
            raise ValueError("feature_spec=raw_harmonic_legacy 只允许 CWRU + --cwru_input_mode raw_harmonic。")
    if args.data_source == "sound_api_cache" and args.feature_spec != "liegroup_v1":
        raise ValueError("sound_api_cache 当前仅允许 feature_spec=liegroup_v1。")
    if args.feature_spec == "liegroup_v1" and args.task == "multi" and bool(getattr(args, "condition_aux", False)):
        raise ValueError("正式 liegroup_v1 多头固定为 risk+fault 主头，condition_aux 必须关闭。")


def _stable_hash_strings(items: List[str]) -> str:
    h = hashlib.sha1()
    for item in sorted(str(x) for x in items):
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_loader_split_summary(name: str, loader: DataLoader) -> Dict[str, Any]:
    ds = loader.dataset
    summary = getattr(ds, "split_summary", None)
    if isinstance(summary, dict):
        out = dict(summary)
        out["split"] = str(name)
        out["n_samples"] = int(out.get("n_samples", len(ds)))
        return out

    report: Dict[str, Any] = {"split": str(name), "n_samples": int(len(ds))}
    if hasattr(ds, "samples"):
        samples = list(getattr(ds, "samples"))
        source_items = [
            str(
                s.get("npz_path")
                or s.get("filepath")
                or s.get("relative_path")
                or s.get("bearing_id")
                or f"{name}_sample"
            )
            for s in samples
        ]
        rb = [int(s.get("risk_binary", 1 if int(s.get("fault_label", 0)) > 0 else 0)) for s in samples]
        cond = [str(s.get("condition_id", "unknown") or "unknown") for s in samples]
        fl = [
            int(s.get("fault_label"))
            for s in samples
            if s.get("fault_label") not in (None, "") and int(s.get("fault_label")) >= 0
        ]
        report["condition_id_dist"] = {str(k): int(v) for k, v in zip(*np.unique(cond, return_counts=True))}
        report["risk_binary_dist"] = {str(k): int(v) for k, v in zip(*np.unique(rb, return_counts=True))}
        report["fault_label_dist"] = {str(k): int(v) for k, v in zip(*np.unique(fl, return_counts=True))} if fl else {}
        report["field_missing_counts"] = {
            "bearing_id": int(sum(1 for s in samples if s.get("bearing_id") in (None, ""))),
            "condition_id": int(sum(1 for s in samples if s.get("condition_id") in (None, ""))),
            "fault_label": int(sum(1 for s in samples if s.get("fault_label") in (None, "") or int(s.get("fault_label", -1)) < 0)),
            "risk_binary": int(sum(1 for s in samples if s.get("risk_binary") in (None, ""))),
        }
        report["source_hash"] = _stable_hash_strings(source_items)
        report["source_preview"] = source_items[:5]
        return report

    idx = getattr(ds, "indices", None)
    labels = getattr(ds, "labels", None)
    condition_ids = getattr(ds, "condition_ids", None)
    metadata = getattr(ds, "sample_metadata", None)
    source_items: List[str] = []
    if idx is not None:
        for raw_idx in np.asarray(idx, dtype=np.int64).tolist():
            if metadata is not None and int(raw_idx) < len(metadata):
                meta = metadata[int(raw_idx)]
                source_items.append(str(meta.get("relative_path") or meta.get("filepath") or f"sample_{int(raw_idx)}"))
            else:
                source_items.append(f"sample_{int(raw_idx)}")
    if idx is not None and labels is not None:
        y = np.asarray(labels)[np.asarray(idx, dtype=np.int64)]
        report["risk_binary_dist"] = {str(k): int(v) for k, v in zip(*np.unique((y > 0).astype(np.int64), return_counts=True))}
        report["fault_label_dist"] = {str(k): int(v) for k, v in zip(*np.unique(y.astype(np.int64), return_counts=True))}
    if idx is not None and condition_ids is not None:
        c = np.array(condition_ids, dtype=object)[np.asarray(idx, dtype=np.int64)]
        report["condition_id_dist"] = {str(k): int(v) for k, v in zip(*np.unique(c, return_counts=True))}
        report["field_missing_counts"] = {
            "condition_id": int(sum(1 for x in c.tolist() if x in (None, ""))),
            "fault_label": 0,
            "risk_binary": 0,
        }
    else:
        report["field_missing_counts"] = {"condition_id": 0, "fault_label": 0, "risk_binary": 0}
    report["source_hash"] = _stable_hash_strings(source_items)
    report["source_preview"] = source_items[:5]
    return report


def sync_resolved_condition_ids_from_loaders(
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> None:
    datasets = [getattr(loader, "dataset", None) for loader in (train_loader, val_loader, test_loader)]
    resolved_test = next(
        (
            getattr(ds, "resolved_test_condition_id")
            for ds in datasets
            if ds is not None and getattr(ds, "resolved_test_condition_id", None) not in (None, "")
        ),
        None,
    )
    resolved_val = next(
        (
            getattr(ds, "resolved_val_condition_id")
            for ds in datasets
            if ds is not None and getattr(ds, "resolved_val_condition_id", None) not in (None, "")
        ),
        None,
    )
    if resolved_test not in (None, ""):
        args.test_condition_id = str(resolved_test)
    if resolved_val not in (None, ""):
        args.val_condition_id = str(resolved_val)


def validate_loaded_data_profile(
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> None:
    summaries = [
        build_loader_split_summary("train", train_loader),
        build_loader_split_summary("val", val_loader),
        build_loader_split_summary("test", test_loader),
    ]
    if args.run_role == "stageB_transfer" or args.acceptance_gate in ("gate_b_diagnosis", "dual_gate"):
        for summary in summaries:
            missing_fault = int(summary.get("field_missing_counts", {}).get("fault_label", 0) or 0)
            if missing_fault > 0:
                raise ValueError(
                    f"Gate B requires explicit fault labels, but split={summary.get('split')} is missing "
                    f"fault_label in {missing_fault} samples."
                )


def build_data_manifest(
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> Dict[str, Any]:
    split_summaries = [
        build_loader_split_summary("train", train_loader),
        build_loader_split_summary("val", val_loader),
        build_loader_split_summary("test", test_loader),
    ]
    split_hashes = [str(s.get("source_hash", "")) for s in split_summaries]
    return {
        "manifest_version": "v1",
        "created_at": datetime.now().isoformat(),
        "data_source": args.data_source,
        "base_dir": args.base_dir if args.data_source == "cwru" else None,
        "cache_dir": args.cache_dir if args.data_source == "sound_api_cache" else None,
        "index_path": args.index_path if args.data_source == "sound_api_cache" else None,
        "condition_policy": args.condition_policy if args.data_source == "sound_api_cache" else None,
        "split_mode": resolve_split_mode(args),
        "test_condition_id": args.test_condition_id,
        "val_condition_id": args.val_condition_id,
        "feature_spec": args.feature_spec,
        "run_role": args.run_role,
        "acceptance_gate": args.acceptance_gate,
        "train_source_hash": split_summaries[0].get("source_hash", ""),
        "split_source_hash": _stable_hash_strings(split_hashes),
        "splits": split_summaries,
    }


def save_data_manifest(data_manifest_path: Path, manifest: Dict[str, Any]) -> None:
    data_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    data_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_task_contract(
    args: argparse.Namespace,
    warnings: List[str],
) -> Dict[str, Any]:
    split_mode = resolve_split_mode(args)
    condition_aux = bool(getattr(args, "condition_aux", False)) if args.task == "multi" else False
    if args.task == "multi":
        multi_heads = {"risk": True, "fault": True, "condition_aux": condition_aux}
    elif args.task == "risk":
        multi_heads = {"risk": True, "fault": False, "condition_aux": False}
    elif args.task in ("arcface", "cls"):
        multi_heads = {"risk": False, "fault": True, "condition_aux": False}
    else:
        multi_heads = {"risk": False, "fault": False, "condition_aux": False}

    label_schema = {
        "risk_binary_definition": (
            f"risk_binary follows risk_semantics='{args.risk_semantics}' (unified_binary => int(fault_label > 0))."
        ),
        "fault_label_definition": (
            "fault_label is the fault class id (CWRU: 0=Normal,1=B,2=IR,3=OR; sound_api_cache: non-negative class id)."
        ),
        "condition_id_definition": (
            "condition_id is the operating condition identifier (load/rpm or mapped condition bucket)."
        ),
    }
    return {
        "contract_version": "v1",
        "data_source": args.data_source,
        "task": args.task,
        "run_role": args.run_role,
        "feature_spec": args.feature_spec,
        "acceptance_gate": args.acceptance_gate,
        "risk_semantics": args.risk_semantics,
        "split_mode": split_mode,
        "test_condition_id": args.test_condition_id,
        "val_condition_id": args.val_condition_id,
        "cwru_input_mode": args.cwru_input_mode if args.data_source == "cwru" else None,
        "cwru_harmonic_orders": (
            [int(x) for x in args.cwru_harmonic_orders] if args.data_source == "cwru" else []
        ),
        "cwru_harmonic_bandwidth_hz": (
            float(args.cwru_harmonic_bandwidth_hz) if args.data_source == "cwru" else None
        ),
        "multi_heads": multi_heads,
        "label_schema": label_schema,
        "warnings": list(dict.fromkeys(str(w) for w in warnings if str(w).strip())),
    }


def save_task_contract(task_contract_path: Path, contract: Dict[str, Any]) -> None:
    task_contract_path.parent.mkdir(parents=True, exist_ok=True)
    task_contract_path.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_model_head_signature(
    task: str,
    model_scale: str,
    embedding_dim: int,
    head_dropout: float,
    head: nn.Module,
    condition_aux: bool,
) -> Dict[str, Any]:
    task_head_name = get_head_checkpoint_name(task).replace(".pth", "")
    head_keys = sorted(head.state_dict().keys())
    return {
        "model_signature": {
            "model_scale": str(model_scale),
            "embedding_dim": int(embedding_dim),
            "head_dropout": float(head_dropout),
        },
        "head_signature": {
            "task_head_name": task_head_name,
            "condition_aux": bool(condition_aux),
            "head_keys": head_keys,
        },
    }


def build_checkpoint_manifest(
    run_name: str,
    task: str,
    data_source: str,
    model_scale: str,
    embedding_dim: int,
    head_dropout: float,
    head: nn.Module,
    condition_aux: bool,
) -> Dict[str, Any]:
    signature = build_model_head_signature(
        task=task,
        model_scale=model_scale,
        embedding_dim=embedding_dim,
        head_dropout=head_dropout,
        head=head,
        condition_aux=condition_aux,
    )
    return {
        "manifest_version": "v1",
        "created_at": datetime.now().isoformat(),
        "run_name": str(run_name),
        "task": str(task),
        "data_source": str(data_source),
        "model_signature": signature["model_signature"],
        "head_signature": signature["head_signature"],
        "contract_ref": "../outputs/task_contract.json",
    }


def save_checkpoint_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _check_init_manifest_compatibility(
    init_dir: Path,
    task: str,
    data_source: str,
    expected_signature: Dict[str, Any],
    warnings: Optional[List[str]] = None,
) -> None:
    manifest_path = init_dir / "manifest.json"
    if not manifest_path.exists():
        contract_warn(
            f"Init checkpoint manifest not found: {manifest_path}. Continue in compatibility mode.",
            warnings,
        )
        return

    manifest = _safe_load_json(manifest_path)
    if manifest is None:
        contract_warn(
            f"Init checkpoint manifest is unreadable: {manifest_path}. Continue in compatibility mode.",
            warnings,
        )
        return

    mismatches: List[str] = []
    if manifest.get("task") != task:
        mismatches.append(f"task mismatch: init={manifest.get('task')} current={task}")
    if manifest.get("data_source") != data_source:
        mismatches.append(
            f"data_source mismatch: init={manifest.get('data_source')} current={data_source}"
        )

    expected_model_sig = expected_signature.get("model_signature", {})
    expected_head_sig = expected_signature.get("head_signature", {})
    model_sig = manifest.get("model_signature", {}) if isinstance(manifest.get("model_signature"), dict) else {}
    head_sig = manifest.get("head_signature", {}) if isinstance(manifest.get("head_signature"), dict) else {}

    for key in ("model_scale", "embedding_dim", "head_dropout"):
        if model_sig.get(key) != expected_model_sig.get(key):
            mismatches.append(
                f"model_signature.{key} mismatch: init={model_sig.get(key)} current={expected_model_sig.get(key)}"
            )
    for key in ("task_head_name", "condition_aux"):
        if head_sig.get(key) != expected_head_sig.get(key):
            mismatches.append(
                f"head_signature.{key} mismatch: init={head_sig.get(key)} current={expected_head_sig.get(key)}"
            )

    init_head_keys = head_sig.get("head_keys", [])
    cur_head_keys = expected_head_sig.get("head_keys", [])
    if not isinstance(init_head_keys, list):
        init_head_keys = []
    if not isinstance(cur_head_keys, list):
        cur_head_keys = []
    if sorted(init_head_keys) != sorted(cur_head_keys):
        mismatches.append(
            f"head_signature.head_keys mismatch: init={len(init_head_keys)} keys, current={len(cur_head_keys)} keys"
        )

    for msg in mismatches:
        contract_warn(
            f"Init manifest compatibility warning ({manifest_path.name}): {msg}. Continue in compatibility mode.",
            warnings,
        )


def _filter_compatible_state_dict(
    module: nn.Module,
    state_dict: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    module_state = module.state_dict()
    compatible: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for key, value in state_dict.items():
        if key not in module_state:
            skipped.append(key)
            continue
        if module_state[key].shape != value.shape:
            skipped.append(key)
            continue
        compatible[key] = value
    return compatible, skipped


def load_init_checkpoint(
    backbone: nn.Module,
    head: nn.Module,
    init_checkpoint_dir: str,
    task: str,
    data_source: str,
    init_mode: str,
    device: torch.device,
    expected_signature: Optional[Dict[str, Any]] = None,
    contract_warnings: Optional[List[str]] = None,
) -> None:
    init_dir = Path(init_checkpoint_dir)
    init_backbone_path = init_dir / "backbone.pth"
    init_head_path = init_dir / get_head_checkpoint_name(task)
    if expected_signature is not None:
        _check_init_manifest_compatibility(
            init_dir=init_dir,
            task=task,
            data_source=data_source,
            expected_signature=expected_signature,
            warnings=contract_warnings,
        )
    if not init_backbone_path.exists():
        raise FileNotFoundError(f"Init failed, missing: {init_backbone_path}")

    backbone.load_state_dict(torch.load(init_backbone_path, map_location="cpu", weights_only=True))

    if init_mode == "backbone_only":
        backbone.to(device)
        head.to(device)
        print(f"Loaded init backbone only: {init_backbone_path}")
        return

    if not init_head_path.exists():
        if init_mode == "strict_full":
            raise FileNotFoundError(f"Init failed, missing: {init_head_path}")
        backbone.to(device)
        head.to(device)
        print(f"Loaded init backbone only; head checkpoint missing: {init_head_path}")
        return

    init_head_state = torch.load(init_head_path, map_location="cpu", weights_only=True)
    if init_mode == "strict_full":
        compatible_head_state, skipped_keys = _filter_compatible_state_dict(head, init_head_state)
        if not skipped_keys:
            head.load_state_dict(init_head_state)
        else:
            missing_in_model = [key for key in skipped_keys if key not in head.state_dict()]
            shape_mismatch = [key for key in skipped_keys if key in head.state_dict()]
            allowed_missing = {"condition_fc.weight", "condition_fc.bias"}
            if set(missing_in_model).issubset(allowed_missing) and not shape_mismatch:
                incompatible = head.load_state_dict(compatible_head_state, strict=False)
                unexpected_after_filter = [key for key in incompatible.unexpected_keys if key not in allowed_missing]
                missing_after_filter = [key for key in incompatible.missing_keys if key not in allowed_missing]
                if unexpected_after_filter or missing_after_filter:
                    raise RuntimeError(
                        "Strict init failed after filtering condition head keys: "
                        f"unexpected={unexpected_after_filter}, missing={missing_after_filter}"
                    )
                print(
                    "Loaded strict_full with condition head tensors skipped because "
                    f"the current head disables condition_aux: {missing_in_model}"
                )
            else:
                raise RuntimeError(
                    "Strict init failed due to incompatible head tensors: "
                    f"missing_in_model={missing_in_model}, shape_mismatch={shape_mismatch}"
                )
        backbone.to(device)
        head.to(device)
        print(f"Loaded init checkpoint dir: {init_dir}")
        return

    compatible_head_state, skipped_keys = _filter_compatible_state_dict(head, init_head_state)
    if compatible_head_state:
        head.load_state_dict(compatible_head_state, strict=False)
        backbone.to(device)
        head.to(device)
        print(
            f"Loaded init checkpoint dir with compatible head tensors: {init_dir} "
            f"(loaded={len(compatible_head_state)}, skipped={len(skipped_keys)})"
        )
        return

    backbone.to(device)
    head.to(device)
    print(f"Loaded init backbone only; no compatible head tensors found in: {init_head_path}")


def save_risk_predictions_csv(
    csv_path: Path,
    preds: np.ndarray,
    targets: np.ndarray,
    meta: List,
    threshold: float = 0.5,
) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["bearing_id", "t", "T", "target", "pred_prob", "pred_label", "npz_path"])
        for i in range(len(preds)):
            m = meta[i] if i < len(meta) else {}
            p = float(preds[i])
            writer.writerow([
                m.get("bearing_id", ""),
                m.get("t", ""),
                m.get("T", ""),
                float(targets[i]),
                p,
                int(p > threshold),
                m.get("npz_path", ""),
            ])


def save_risk_condition_metrics_csv(
    csv_path: Path,
    preds: np.ndarray,
    targets: np.ndarray,
    meta: List,
    threshold: float = 0.5,
) -> None:
    """鎸?condition_id 瀵煎嚭 risk 鎸囨爣锛屼究浜庤法宸ュ喌鍒嗘瀽銆?"""
    groups: Dict[str, List[int]] = {}
    for i in range(len(preds)):
        m = meta[i] if i < len(meta) else {}
        cid = str(m.get("condition_id", "unknown") or "unknown")
        groups.setdefault(cid, []).append(i)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition_id", "n_samples", "acc", "auc", "pr_auc", "balanced_acc", "f1", "normal_recall"])
        for cid in sorted(groups.keys()):
            idx = groups[cid]
            p = preds[idx]
            t = targets[idx]
            m = compute_binary_metrics(p, t, threshold=threshold)
            writer.writerow([
                cid,
                len(idx),
                m.get("acc", ""),
                m.get("auc", ""),
                m.get("pr_auc", ""),
                m.get("balanced_acc", ""),
                m.get("f1", ""),
                m.get("normal_recall", ""),
            ])


def save_risk_domain_metrics_csv(
    csv_path: Path,
    rows: List[Dict[str, float]],
) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["domain_id", "n_samples", "acc", "auc", "pr_auc", "balanced_acc", "f1", "normal_recall"])
        for r in rows:
            writer.writerow([
                r.get("domain_id", ""),
                r.get("n_samples", 0),
                r.get("acc", ""),
                r.get("auc", ""),
                r.get("pr_auc", ""),
                r.get("balanced_acc", ""),
                r.get("f1", ""),
                r.get("normal_recall", ""),
            ])


def estimate_pos_weight_from_loader(train_loader: DataLoader) -> float:
    neg = 0
    pos = 0
    for batch in train_loader:
        if len(batch) == 3:
            _, y, _ = batch
        else:
            _, y = batch
        if isinstance(y, dict):
            y_tensor = y.get("risk")
            if y_tensor is None:
                continue
            y_np = y_tensor.detach().cpu().numpy().astype(np.int64).reshape(-1)
        else:
            y_np = y.detach().cpu().numpy().astype(np.int64).reshape(-1)
        pos += int((y_np > 0).sum())
        neg += int((y_np == 0).sum())
    if pos <= 0:
        return 1.0
    return float(max(1.0, neg / max(1, pos)))


def semantic_check_report(
    data_source: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> Dict:
    return {
        "data_source": data_source,
        "splits": [
            build_loader_split_summary("train", train_loader),
            build_loader_split_summary("val", val_loader),
            build_loader_split_summary("test", test_loader),
        ],
    }


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = not bool(deterministic)


def main():
    parser = argparse.ArgumentParser(description='璁?粌妯″瀷')
    parser.add_argument(
        '--data_source',
        type=str,
        choices=['cwru', 'sound', 'sound_api', 'sound_api_cache'],
        default='sound_api_cache',
        help='鏁版嵁婧愶紙榛樿? sound_api_cache锛屼綔涓?XJTU 涓荤嚎璁?粌鍏ュ彛锛?'
    )
    parser.add_argument(
        '--task',
        type=str,
        choices=['hi', 'risk', 'arcface', 'multi'],
        default='risk',
        help='浠诲姟绫诲瀷: hi (鍋ュ悍鎸囨暟鍥炲綊), risk (椋庨櫓棰勬祴), arcface (鍒嗙被), multi (risk+fault+condition 澶氬ご)'
    )
    parser.add_argument(
        '--risk_semantics',
        type=str,
        choices=['unified_binary'],
        default='unified_binary',
        help='risk 璇?箟瀹氫箟锛堥粯璁ょ粺涓?涓?healthy/faulty 浜屽?硷級'
    )
    parser.add_argument(
        '--run_role',
        type=str,
        choices=['auto', 'stageA_pretrain', 'stageB_transfer', 'baseline'],
        default='auto',
        help='Run role metadata for product mainline tracking'
    )
    parser.add_argument(
        '--feature_spec',
        type=str,
        choices=['auto', 'liegroup_v1', 'raw_legacy', 'raw_harmonic_legacy'],
        default='auto',
        help='Feature-line contract stored in config/task_contract'
    )
    parser.add_argument(
        '--acceptance_gate',
        type=str,
        choices=['auto', 'gate_a_product', 'gate_b_diagnosis', 'dual_gate'],
        default='auto',
        help='Acceptance gate metadata used by promotion/reporting'
    )
    parser.add_argument(
        '--use_condition_weight',
        action='store_true',
        default=True,
        help='risk 浠诲姟鍚?敤宸ュ喌鏉冮噸锛堥粯璁ゅ紑鍚?級'
    )
    parser.add_argument(
        '--no_condition_weight',
        action='store_true',
        help='鍏抽棴 risk 宸ュ喌鏉冮噸锛堣皟璇?瀵圭収瀹為獙鐢?級'
    )
    parser.add_argument(
        '--eval_protocol',
        type=str,
        choices=['in_domain', 'leave_one_domain_out'],
        default='leave_one_domain_out',
        help='璇勪及鍗忚?锛堥粯璁ょ暀涓?鍩熸祴璇曪級'
    )
    parser.add_argument(
        '--test_domain',
        type=str,
        choices=['cwru', 'sound_api_cache'],
        default='cwru',
        help='leave_one_domain_out 鏃剁殑鐩?爣娴嬭瘯鍩?'
    )
    parser.add_argument(
        '--semantic_check_only',
        action='store_true',
        help='浠呭仛璇?箟涓?鑷存?ф?鏌ュ苟杈撳嚭鎶ュ憡锛屼笉璁?粌'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='鎵瑰ぇ灏?(榛樿?: 128 for cwru, 8 for sound/sound_api)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=30,
        help='璁?粌杞?暟'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-3,
        help='瀛︿範鐜?'
    )
    parser.add_argument(
        '--optimizer',
        type=str,
        choices=['adam', 'adamw'],
        default='adamw',
        help='浼樺寲鍣ㄧ被鍨嬶紙榛樿? adamw锛?'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-4,
        help='鏉冮噸琛板噺绯绘暟'
    )
    parser.add_argument(
        '--scheduler',
        type=str,
        choices=['none', 'cosine', 'plateau'],
        default='cosine',
        help='瀛︿範鐜囪皟搴﹀櫒锛堥粯璁?cosine锛?'
    )
    parser.add_argument(
        '--min_lr',
        type=float,
        default=1e-6,
        help='璋冨害鍣ㄦ渶灏忓?涔犵巼'
    )
    parser.add_argument(
        '--early_stop_patience',
        type=int,
        default=10,
        help='鏃╁仠鑰愬績杞?暟锛?=0 鍏抽棴锛?'
    )
    parser.add_argument(
        '--early_stop_min_delta',
        type=float,
        default=1e-4,
        help='鏃╁仠鏈?灏忔彁鍗囬槇鍊?'
    )
    parser.add_argument(
        '--split_ratio',
        type=float,
        nargs=3,
        default=[0.7, 0.15, 0.15],
        help='鏁版嵁闆嗗垝鍒嗘瘮渚?[train val test]'
    )
    parser.add_argument(
        '--split_mode',
        type=str,
        choices=['random', 'leave_one_condition_out'],
        default='random',
        help='CWRU 鍒囧垎鏂瑰紡: random 鎴?leave_one_condition_out'
    )
    parser.add_argument(
        '--sound_split_mode',
        type=str,
        choices=['bearing', 'leave_one_condition_out'],
        default='bearing',
        help='sound_api_cache 鍒囧垎鏂瑰紡: bearing 鎴?leave_one_condition_out'
    )
    parser.add_argument(
        '--condition_map_path',
        type=str,
        default=None,
        help='bearing_id->condition_id 鏄犲皠鏂囦欢(.csv/.json)锛岀敤浜?leave_one_condition_out'
    )
    parser.add_argument(
        '--condition_policy',
        type=str,
        choices=['xjtu_3cond', 'none'],
        default='xjtu_3cond',
        help='鏈?彁渚?condition_map 鏃剁殑宸ュ喌鎺ㄦ柇绛栫暐'
    )
    parser.add_argument(
        '--base_dir',
        type=str,
        default='cwru_processed',
        help='CWRU 澶勭悊鍚庢暟鎹?洰褰?(signals.npy/labels.npy)'
    )
    parser.add_argument(
        '--master_labels_path',
        type=str,
        default=None,
        help='缁熶竴鏍囩?琛?CSV 璺?緞锛屽寘鍚?sample_id/fault_binary/condition_id'
    )
    parser.add_argument(
        '--label_source_policy',
        type=str,
        default='any',
        help='鏍囩?鏉ユ簮杩囨护绛栫暐: any/dataset_rule/alarm/manual'
    )
    parser.add_argument(
        '--label_version',
        type=str,
        default='latest',
        help='鏍囩?鐗堟湰杩囨护锛宭atest 琛ㄧず涓嶈繃婊ょ増鏈?'
    )
    parser.add_argument(
        '--test_condition_id',
        type=str,
        default=None,
        help='leave_one_condition_out 鏃舵寚瀹氭祴璇曞伐鍐?ID'
    )
    parser.add_argument(
        '--val_condition_id',
        type=str,
        default=None,
        help='leave_one_condition_out validate condition ID'
    )
    parser.add_argument(
        '--cwru_input_mode',
        type=str,
        choices=['raw', 'raw_harmonic', 'as_is'],
        default='raw_harmonic',
        help='CWRU input mode: raw / raw_harmonic / as_is'
    )
    parser.add_argument(
        '--cwru_harmonic_orders',
        type=int,
        nargs='+',
        default=[1, 2, 3],
        help='Harmonic orders used by raw_harmonic mode'
    )
    parser.add_argument(
        '--cwru_harmonic_bandwidth_hz',
        type=float,
        default=5.0,
        help='Band width around each harmonic target in Hz'
    )
    parser.add_argument(
        '--split_dump_dir',
        type=str,
        default='experiments/outputs/splits',
        help='鍒囧垎瀵煎嚭鐩?綍'
    )
    parser.add_argument(
        '--horizon',
        type=int,
        default=None,
        help='椋庨櫓棰勬祴鐨勬椂闂寸獥鍙ｏ紙浠呯敤浜?risk 浠诲姟锛?'
    )
    parser.add_argument(
        '--risk_threshold',
        type=float,
        default=0.5,
        help='椋庨櫓棰勬祴闃堝?硷紙榛樿? 0.5锛?'
    )
    parser.add_argument(
        '--calibrate_threshold',
        action='store_true',
        help='鍦ㄩ獙璇侀泦鑷?姩鏍″噯椋庨櫓闃堝?硷紙F1 鏈?浼橈級'
    )
    parser.add_argument(
        '--calibrate_sign',
        action='store_true',
        default=True,
        help='鍦ㄩ獙璇侀泦鑷?姩鏍″噯椋庨櫓鍒嗘暟鏂瑰悜锛坣ormal / inverted锛岄粯璁ゅ紑鍚?級'
    )
    parser.add_argument(
        '--no_calibrate_sign',
        action='store_true',
        help='鍏抽棴椋庨櫓鍒嗘暟鏂瑰悜鑷?姩鏍″噯'
    )
    parser.add_argument(
        '--risk_calibration_metric',
        type=str,
        choices=['balanced_acc', 'f1'],
        default='balanced_acc',
        help='椋庨櫓鍚庡?鐞嗘牎鍑嗙洰鏍囷紙榛樿? balanced_acc锛?'
    )
    parser.add_argument(
        '--risk_score_direction',
        type=str,
        choices=['auto', 'normal', 'inverted'],
        default='auto',
        help='椋庨櫓鍒嗘暟鏂瑰悜: auto(楠岃瘉闆嗚嚜鍔ㄦ牎鍑? / normal / inverted'
    )
    # sound_api_cache 鐩稿叧鍙傛暟
    parser.add_argument(
        '--cache_dir',
        type=str,
        default='datasets/sound_api/cache_npz',
        help='NPZ 缂撳瓨鐩?綍锛堜粎鐢ㄤ簬 sound_api_cache锛?'
    )
    parser.add_argument(
        '--index_path',
        type=str,
        default=None,
        help='index.csv 璺?緞锛堝彲閫夛紝浠呯敤浜?sound_api_cache锛?'
    )
    # sound_api 鐩稿叧鍙傛暟
    parser.add_argument(
        '--audio_dir',
        type=str,
        default=None,
        help='闊抽?鏂囦欢鐩?綍 (浠呯敤浜?sound_api 鏁版嵁婧?'
    )
    parser.add_argument(
        '--sound_data_dir',
        type=str,
        default='澹伴煶鑳介噺鏇茬嚎鏁版嵁',
        help='鏈?湴 xlsx 澹伴煶鏁版嵁鐩?綍 (浠呯敤浜?sound 鏁版嵁婧?'
    )
    parser.add_argument(
        '--sound_log1p_volume',
        action='store_true',
        default=True,
        help='sound 鏁版嵁婧愪娇鐢?log1p(volume)+density锛堥粯璁ゅ紑鍚?級'
    )
    parser.add_argument(
        '--no_sound_log1p_volume',
        action='store_true',
        help='鍏抽棴 sound 鏁版嵁婧愮殑 log1p(volume) 鍙樻崲锛堝?鐓у疄楠岋級'
    )
    parser.add_argument(
        '--sound_metadata_path',
        type=str,
        default='cwru_processed/metadata.json',
        help='sound 鏁版嵁婧愭爣绛惧厓鏁版嵁璺?緞 (榛樿?浣跨敤 CWRU metadata.json)'
    )
    parser.add_argument(
        '--api_cache_dir',
        type=str,
        default='sound_api_cache',
        help='API鍝嶅簲缂撳瓨鐩?綍 (浠呯敤浜?sound_api 鏁版嵁婧?'
    )
    parser.add_argument(
        '--use_api_cache',
        action='store_true',
        default=True,
        help='鏄?惁浣跨敤API缂撳瓨 (浠呯敤浜?sound_api 鏁版嵁婧?'
    )
    parser.add_argument(
        '--eval_only',
        action='store_true',
        help='浠呭姞杞?checkpoint 鍦ㄦ祴璇曢泦涓婅瘎浼帮紝涓嶈?缁?'
    )
    parser.add_argument(
        '--allow_cwru_train',
        action='store_true',
        help='鍏佽?鍦?CWRU 涓婅?缁冿紙榛樿?鍏抽棴锛孋WRU 浠呯敤浜庤瘎浼帮級'
    )
    parser.add_argument(
        '--checkpoint_dir',
        type=str,
        default='checkpoints',
        help='checkpoint 鐩?綍 (eval_only 鏃朵娇鐢?'
    )
    parser.add_argument(
        '--init_checkpoint_dir',
        type=str,
        default=None,
        help='璁?粌鍓嶅垵濮嬪寲鏉冮噸鐩?綍锛堝彲閫夛級锛屽寘鍚?backbone.pth 鍜?<task>_head.pth'
    )
    parser.add_argument(
        '--init_backbone_only',
        action='store_true',
        help='鍒濆?鍖栨椂浠呭姞杞?backbone.pth锛岃烦杩?head 鏉冮噸妫?鏌ュ拰鍔犺浇'
    )
    parser.add_argument(
        '--init_mode',
        type=str,
        choices=['strict_full', 'backbone_only', 'full_if_compatible'],
        default='strict_full',
        help='Init mode when --init_checkpoint_dir is set'
    )
    parser.add_argument(
        '--freeze_backbone',
        action='store_true',
        help='浠呰?缁冧换鍔?head锛屽喕缁?backbone锛堢敤浜庣洰鏍囧煙灏忔?閫傞厤锛?'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        metavar='cuda|cpu|xpu|dml',
        help='杩愯?璁惧?: cuda(NVIDIA)/cpu/xpu(Intel IPEX)/dml(Windows 鏍告樉锛屾帹鑽?pip install torch-directml)'
    )
    parser.add_argument(
        '--max_test_samples',
        type=int,
        default=None,
        help='蹇??熼獙璇佹椂浠呯敤娴嬭瘯闆嗗墠 N 涓?牱鏈?紙eval_only 鏃舵湁鏁堬級'
    )
    parser.add_argument(
        '--fast_eval',
        action='store_true',
        help='绾?5 鍒嗛挓鍐呰窇瀹岋細64 鏍锋湰 + batch32锛屼粎 eval_only 鏃舵湁鏁?'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=0,
        metavar='N',
        help='DataLoader 鐨?num_workers锛堝?杩涚▼鍔犺浇锛屾湰鏈?4060+12900H 鍙?瘯 --workers 6锛?'
    )
    parser.add_argument(
        '--amp',
        action='store_true',
        help='浣跨敤娣峰悎绮惧害 (FP16) 璁?粌锛屽姞閫熷苟鐪佹樉瀛橈紙浠?CUDA锛?'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='鍏ㄥ眬闅忔満绉嶅瓙锛堥粯璁?42锛?'
    )
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='鍚?敤纭?畾鎬фā寮忥紙鏇村彲澶嶇幇锛屼絾鍙?兘鐣ユ參锛?'
    )
    parser.add_argument(
        '--model_scale',
        type=str,
        choices=['base', 'large', 'xlarge'],
        default='base',
        help='妯″瀷瑙勬ā锛歜ase(榛樿?) / large / xlarge(鏇村ぇ)'
    )
    parser.add_argument(
        '--embedding_dim',
        type=int,
        default=None,
        help='embedding 缁村害锛堥粯璁? base=512, large=768, xlarge=1024锛?'
    )
    parser.add_argument(
        '--head_dropout',
        type=float,
        default=0.0,
        help='澶撮儴 dropout 姣斾緥锛堥粯璁?0.0锛屾墿瀹规ā鍨嬪彲鐢?0.1锛?'
    )
    parser.add_argument(
        '--loss_w_risk',
        type=float,
        default=1.0,
        help='multi ?? risk ???????? 1.0?'
    )
    parser.add_argument(
        '--loss_w_fault',
        type=float,
        default=1.0,
        help='multi ?? fault ???????? 1.0?'
    )
    parser.add_argument(
        '--condition_aux',
        action='store_true',
        help='Enable condition auxiliary head for multi-task training/eval'
    )
    parser.add_argument(
        '--no_condition_aux',
        action='store_true',
        help='Disable condition auxiliary head for multi-task training/eval'
    )
    parser.add_argument(
        '--loss_w_condition',
        type=float,
        default=0.5,
        help='multi ?? condition ???????? 0.5?'
    )
    parser.add_argument(
        '--fault_subgroup_balance',
        action='store_true',
        help='multi 璁?粌鏃跺? fault 澶存寜 (fault,sensor,sampling_rate,diameter) 瀛愮兢鍋氬钩琛″姞鏉?'
    )
    parser.add_argument(
        '--fault_consistency_w',
        type=float,
        default=0.0,
        help='multi 璁?粌鏃?fault 澶存枃浠跺唴涓?鑷存?ф崯澶辨潈閲嶏紙榛樿? 0.0 鍏抽棴锛?'
    )
    parser.add_argument(
        '--fault_agg_mode',
        type=str,
        choices=['window', 'file_chunk'],
        default='window',
        help='multi 鐨?fault 澶磋?缁?璇勪及绮掑害锛歸indow 鎴?file_chunk'
    )
    parser.add_argument(
        '--fault_agg_chunk_size',
        type=int,
        default=8,
        help='fault_agg_mode=file_chunk 鏃讹紝姣忎釜鏂囦欢鐗囨?鍖呭惈鐨勭獥鍙ｆ暟'
    )
    parser.add_argument(
        '--runs_root',
        type=str,
        default='experiments/runs',
        help='瀹為獙鑷?姩褰掓。鏍圭洰褰?'
    )
    parser.add_argument(
        '--run_name',
        type=str,
        default=None,
        help='瀹為獙褰掓。鐩?綍鍚嶏紙榛樿?鑷?姩鐢熸垚锛?'
    )
    parser.add_argument(
        '--no_archive',
        action='store_true',
        help='鍏抽棴鑷?姩褰掓。锛堜笉寤鸿?锛?'
    )
    
    args = parser.parse_args()
    if getattr(args, "no_condition_weight", False):
        args.use_condition_weight = False
    if getattr(args, "no_condition_aux", False):
        args.condition_aux = False
    if getattr(args, "no_calibrate_sign", False):
        args.calibrate_sign = False
    if getattr(args, "no_sound_log1p_volume", False):
        args.sound_log1p_volume = False
    if getattr(args, "init_backbone_only", False):
        args.init_mode = "backbone_only"
    if args.task == "multi" and (not bool(args.condition_aux)):
        args.loss_w_condition = 0.0
    resolve_runtime_metadata(args)
    forced_risk_direction = (
        args.risk_score_direction
        if args.task in ("risk", "multi") and args.risk_score_direction in ("normal", "inverted")
        else None
    )

    # 榛樿?绛栫暐锛歑JTU 涓荤嚎璁?粌锛孋WRU 浠呰瘎浼?
    if args.data_source == 'cwru' and (not args.allow_cwru_train) and (not args.eval_only):
        args.eval_only = True
        print("绛栫暐鎻愮ず: 褰撳墠榛樿?灏?CWRU 浣滀负璇勪及闆嗭紝宸茶嚜鍔ㄥ惎鐢?--eval_only銆?")
        print("濡傞渶鍦?CWRU 涓婅?缁冿紝璇锋樉寮忔坊鍔?--allow_cwru_train銆?")

    if args.eval_only and args.fast_eval:
        if not args.max_test_samples or args.max_test_samples > 64:
            args.max_test_samples = 64

    validate_runtime_profile_args(args)

    set_global_seed(args.seed, deterministic=args.deterministic)
    
    # 鍙傛暟鎻愮ず锛歳isk 浠诲姟鐜颁娇鐢ㄧ湡瀹?fault_label锛屼笉鍐嶅己鍒朵緷璧?horizon
    if args.task == 'risk' and args.horizon is None:
        print("鎻愮ず: risk 浠诲姟褰撳墠浣跨敤鐪熷疄鏍囩?锛坒ault_label锛夛紝鏈?彁渚?--horizon 涔熷彲璁?粌銆?")
    
    # sound_api_cache + arcface 宸叉敮鎸侊紙NPZ 涓?繕鍘?fault_label 鍚庤繃婊ゆ棤鏍囩?鏍锋湰锛?
    # 鏍规嵁鏁版嵁婧愯?缃?粯璁?batch_size
    if args.batch_size is None:
        batch_size = 8 if args.data_source in ['sound', 'sound_api', 'sound_api_cache'] else 128
    else:
        batch_size = args.batch_size
    
    epochs = args.epochs
    lr = args.lr
    split_ratio = tuple(args.split_ratio)
    if args.embedding_dim:
        embedding_dim = args.embedding_dim
    elif args.model_scale == "xlarge":
        embedding_dim = 1024
    elif args.model_scale == "large":
        embedding_dim = 768
    else:
        embedding_dim = 512

    if args.device is not None:
        if args.device not in ('cuda', 'cpu', 'xpu', 'dml'):
            raise ValueError("--device 浠呮敮鎸?cuda / cpu / xpu / dml")
        if args.device == 'xpu':
            try:
                import intel_extension_for_pytorch as ipex  # noqa: F401
            except ImportError:
                raise RuntimeError(
                    "浣跨敤 --device xpu 闇?鍏堝畨瑁? pip install intel-extension-for-pytorch"
                )
            device = torch.device("xpu")
            if not torch.xpu.is_available():
                raise RuntimeError("鏈??娴嬪埌 Intel XPU锛岃?纭??宸插畨瑁呮牳鏄鹃┍鍔ㄤ笌 intel-extension-for-pytorch")
        elif args.device == 'dml':
            try:
                import torch_directml
                device = torch_directml.device()
            except ImportError:
                raise RuntimeError(
                    "浣跨敤 --device dml 闇?鍏堝畨瑁? pip install torch-directml 锛圵indows 涓嬬敤 Intel/AMD 鏍告樉鍔犻?燂級"
                )
        else:
            device = torch.device(args.device)
            if device.type == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError("鎸囧畾浜?--device cuda 浣嗗綋鍓嶇幆澧冩棤鍙?敤 GPU")
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            try:
                import torch_directml
                device = torch_directml.device()
            except ImportError:
                try:
                    import intel_extension_for_pytorch as ipex  # noqa: F401
                    device = torch.device("xpu") if torch.xpu.is_available() else torch.device("cpu")
                except ImportError:
                    device = torch.device("cpu")
    use_dml = (args.device == "dml")
    print(f"浣跨敤璁惧?: {device}")
    print(f"鏁版嵁婧? {args.data_source}")
    print(f"浠诲姟: {args.task}")
    print(f"鎵瑰ぇ灏? {batch_size}, 璁?粌杞?暟: {epochs}, 瀛︿範鐜? {lr}")
    print(f"妯″瀷瑙勬ā: {args.model_scale}, embedding_dim: {embedding_dim}, head_dropout: {args.head_dropout}")
    print(f"闅忔満绉嶅瓙: {args.seed}, deterministic={args.deterministic}")
    if args.task == "multi" and args.data_source != "cwru":
        raise ValueError("task=multi 褰撳墠浠呮敮鎸?CWRU锛岃?浣跨敤 --data_source cwru")
    print(
        f"product metadata: run_role={args.run_role}, "
        f"feature_spec={args.feature_spec}, acceptance_gate={args.acceptance_gate}"
    )
    multi_condition_eval_mode = resolve_multi_condition_eval_mode(args)
    if args.task == "multi" and multi_condition_eval_mode == "open_set_auxiliary":
        print("LOCO 涓?condition 澶翠粎浣滀负杈呭姪浠诲姟锛涗富閫夋ā涓庝富缁撹?鍙?湅 risk/fault銆?")
    if args.data_source == "sound_api_cache":
        print("杩愯?妯″紡: XJTU 浼樺厛涓荤嚎锛坰ound_api_cache锛?")
    elif args.data_source == "cwru":
        mode = "eval_only" if args.eval_only and not args.allow_cwru_train else "train_eval"
        print(f"杩愯?妯″紡: CWRU {mode}")

    # 鑷?姩褰掓。鐩?綍锛堟瘡娆″疄楠岀嫭绔嬩繚瀛橈級
    run_name = args.run_name or build_run_name(args)
    if args.no_archive:
        run_dir = Path(".")
        ckpt_out_dir = Path("checkpoints")
        outputs_dir = Path("experiments/outputs")
        plots_dir = outputs_dir / "plots"
        metrics_path = outputs_dir / "metrics.csv"
        overall_metrics_path = outputs_dir / "overall_metrics.csv"
        risk_pred_path = outputs_dir / "risk_predictions.csv"
        risk_cond_metrics_path = outputs_dir / "risk_condition_metrics.csv"
        risk_domain_metrics_path = outputs_dir / "risk_domain_metrics.csv"
        per_condition_metrics_path = outputs_dir / "per_condition_metrics.csv"
        per_domain_metrics_path = outputs_dir / "per_domain_metrics.csv"
        risk_score_direction_path = outputs_dir / "risk_score_direction.txt"
        risk_metrics_path = outputs_dir / "risk_metrics.csv"
        fault_metrics_path = outputs_dir / "fault_metrics.csv"
        condition_metrics_path = outputs_dir / "condition_metrics.csv"
    else:
        run_dir = Path(args.runs_root) / run_name
        ckpt_out_dir = run_dir / "checkpoints"
        outputs_dir = run_dir / "outputs"
        plots_dir = outputs_dir / "plots"
        metrics_path = outputs_dir / "metrics.csv"
        overall_metrics_path = outputs_dir / "overall_metrics.csv"
        risk_pred_path = outputs_dir / "risk_predictions.csv"
        risk_cond_metrics_path = outputs_dir / "risk_condition_metrics.csv"
        risk_domain_metrics_path = outputs_dir / "risk_domain_metrics.csv"
        per_condition_metrics_path = outputs_dir / "per_condition_metrics.csv"
        per_domain_metrics_path = outputs_dir / "per_domain_metrics.csv"
        risk_score_direction_path = outputs_dir / "risk_score_direction.txt"
        risk_metrics_path = outputs_dir / "risk_metrics.csv"
        fault_metrics_path = outputs_dir / "fault_metrics.csv"
        condition_metrics_path = outputs_dir / "condition_metrics.csv"
        ckpt_out_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "outputs" / "splits").mkdir(parents=True, exist_ok=True)
        save_run_config(run_dir, args, device)
        print(f"瀹為獙褰掓。鐩?綍: {run_dir}")

    outputs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out_dir.mkdir(parents=True, exist_ok=True)
    task_contract_path = outputs_dir / "task_contract.json"
    data_manifest_path = outputs_dir / "data_manifest.json"

    def calibrate_risk_with_config(
        targets: np.ndarray,
        probs: np.ndarray,
        default_threshold: float,
    ) -> Dict[str, float]:
        """鎸?CLI 绾︽潫杩涜?椋庨櫓鍚庡?鐞嗘牎鍑嗐??"""
        if forced_risk_direction in ("normal", "inverted"):
            fixed_scores = apply_risk_direction(probs, forced_risk_direction)
            cal = calibrate_risk_postprocess(
                targets=targets,
                probs=fixed_scores,
                default_threshold=default_threshold,
                allow_invert=False,
                tune_threshold=bool(args.calibrate_threshold),
                metric=args.risk_calibration_metric,
            )
            return {
                "direction": forced_risk_direction,
                "threshold": float(cal.get("threshold", default_threshold)),
                "score": float(cal.get("score", 0.0)),
                "auc": float(cal.get("auc", 0.0)),
            }
        return calibrate_risk_postprocess(
            targets=targets,
            probs=probs,
            default_threshold=default_threshold,
            allow_invert=bool(args.calibrate_sign),
            tune_threshold=bool(args.calibrate_threshold),
            metric=args.risk_calibration_metric,
        )

    # 鏁版嵁鍔犺浇
    workers = getattr(args, 'workers', 0)
    if args.data_source == 'sound':
        print("\n鍔犺浇澹伴煶鑳介噺鏇茬嚎鏁版嵁锛堜粠鏈?湴xlsx鏂囦欢锛?..")
        train_loader, val_loader, test_loader = get_sound_dataloaders(
            batch_size=batch_size,
            split_ratio=split_ratio,
            sound_data_dir=args.sound_data_dir,
            metadata_path=args.sound_metadata_path,
            task=args.task,
            risk_semantics=args.risk_semantics,
            use_log1p_volume=args.sound_log1p_volume,
            seed=args.seed,
            num_workers=workers,
        )
    elif args.data_source == 'sound_api':
        print("\n鍔犺浇澹伴煶鑳介噺鏇茬嚎鏁版嵁锛堜粠API鑾峰彇锛?..")
        if args.audio_dir is None:
            raise ValueError("浣跨敤 sound_api 鏁版嵁婧愭椂蹇呴』鎸囧畾 --audio_dir 鍙傛暟")
        train_loader, val_loader, test_loader = get_sound_api_dataloaders(
            audio_dir=args.audio_dir,
            batch_size=batch_size,
            split_ratio=split_ratio,
            cache_dir=args.api_cache_dir,
            use_cache=args.use_api_cache,
            num_workers=workers,
        )
    elif args.data_source == 'sound_api_cache':
        print("\n鍔犺浇澹伴煶鑳介噺鏇茬嚎鏁版嵁锛堜粠NPZ缂撳瓨锛?..")
        train_loader, val_loader, test_loader = get_sound_api_cache_dataloaders(
            batch_size=batch_size,
            split_ratio=split_ratio,
            cache_dir=args.cache_dir,
            index_path=args.index_path,
            split_mode=args.sound_split_mode,
            condition_map_path=args.condition_map_path,
            condition_policy=args.condition_policy,
            test_condition_id=args.test_condition_id,
            val_condition_id=args.val_condition_id,
            task=args.task,
            risk_semantics=args.risk_semantics,
            use_condition_weight=args.use_condition_weight,
            horizon=args.horizon,
            num_workers=workers,
            seed=args.seed,
        )
        split_dump_dir = args.split_dump_dir
        if not args.no_archive and split_dump_dir == 'experiments/outputs/splits':
            split_dump_dir = str(run_dir / "outputs" / "splits")
        dump_split_files_for_sound_cache(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            split_dump_dir=split_dump_dir,
        )
    else:
        print("\n鍔犺浇 CWRU 澶勭悊鍚庣殑鏁版嵁...")
        split_dump_dir = args.split_dump_dir
        if not args.no_archive and split_dump_dir == 'experiments/outputs/splits':
            split_dump_dir = str(run_dir / "outputs" / "splits")
        if args.task == "multi":
            train_loader, val_loader, test_loader = get_cwru_multi_dataloaders(
                batch_size=batch_size,
                split_ratio=split_ratio,
                base_dir=args.base_dir,
                split_mode=args.split_mode,
                test_condition_id=args.test_condition_id,
                val_condition_id=args.val_condition_id,
                risk_semantics=args.risk_semantics,
                num_workers=workers,
                seed=args.seed,
                fault_subgroup_balance=bool(args.fault_subgroup_balance),
                fault_agg_mode=str(args.fault_agg_mode),
                fault_agg_chunk_size=int(args.fault_agg_chunk_size),
                cwru_input_mode=args.cwru_input_mode,
                cwru_harmonic_orders=tuple(int(x) for x in args.cwru_harmonic_orders),
                cwru_harmonic_bandwidth_hz=float(args.cwru_harmonic_bandwidth_hz),
            )
        else:
            train_loader, val_loader, test_loader = get_dataloaders(
                batch_size=batch_size,
                split_ratio=split_ratio,
                base_dir=args.base_dir,
                split_mode=args.split_mode,
                master_labels_path=args.master_labels_path,
                label_source_policy=args.label_source_policy,
                label_version=args.label_version,
                risk_semantics=args.risk_semantics,
                test_condition_id=args.test_condition_id,
                val_condition_id=args.val_condition_id,
                num_workers=workers,
                seed=args.seed,
                cwru_input_mode=args.cwru_input_mode,
                cwru_harmonic_orders=tuple(int(x) for x in args.cwru_harmonic_orders),
                cwru_harmonic_bandwidth_hz=float(args.cwru_harmonic_bandwidth_hz),
            )
        dump_split_files_for_cwru(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            split_dump_dir=split_dump_dir,
        )

    sync_resolved_condition_ids_from_loaders(
        args=args,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    validate_loaded_data_profile(
        args=args,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    if not args.no_archive:
        save_run_config(run_dir, args, device)

    contract_warnings = collect_contract_warnings_from_loaders(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    data_manifest = build_data_manifest(
        args=args,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    save_data_manifest(data_manifest_path=data_manifest_path, manifest=data_manifest)
    task_contract = build_task_contract(args=args, warnings=contract_warnings)
    save_task_contract(task_contract_path=task_contract_path, contract=task_contract)
    print(f"Data manifest saved: {data_manifest_path}")
    print(f"Task/data contract saved: {task_contract_path}")

    if args.semantic_check_only:
        report = semantic_check_report(
            data_source=args.data_source,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
        )
        sem_path = outputs_dir / "semantic_check.json"
        sem_path.parent.mkdir(parents=True, exist_ok=True)
        sem_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"璇?箟妫?鏌ュ畬鎴? {sem_path}")
        return

    # 妯″瀷鍒濆?鍖栵紙DirectML 瀵归儴鍒?1D 绠楀瓙鏀?寔鏈夐檺锛屽け璐ュ垯鍥為?? CPU锛?
    backbone = build_backbone(
        in_channels=2,
        embedding_dim=embedding_dim,
        model_scale=args.model_scale,
    )
    try:
        backbone = backbone.to(device)
    except RuntimeError:
        if use_dml:
            device = torch.device("cpu")
            backbone = backbone.to(device)
            print("璀﹀憡: DirectML 鏃犳硶鍔犺浇璇ユā鍨嬶紝宸插洖閫?鍒?CPU銆?")
        else:
            raise

    condition_aux_enabled = bool(getattr(args, "condition_aux", False)) if args.task == "multi" else False
    if args.task == 'hi':
        head = RegressionHead(in_features=embedding_dim, dropout=args.head_dropout).to(device)
        criterion = nn.MSELoss()
        train_fn = train_one_epoch_regression
        if args.data_source == 'sound_api_cache':
            eval_fn = evaluate_regression
        else:
            eval_fn = lambda b, h, c, d, dev: (0.0, 0.0)  # placeholder
    elif args.task == 'risk':
        head = BinaryClassificationHead(in_features=embedding_dim, dropout=args.head_dropout).to(device)
        pos_weight_value = estimate_pos_weight_from_loader(train_loader)
        pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight_tensor)
        print(f"risk pos_weight(train-only): {pos_weight_value:.4f}")
        train_fn = train_one_epoch_binary
        eval_fn = evaluate_binary
    elif args.task == 'multi':
        sample_ds = train_loader.dataset
        condition_vocab = getattr(sample_ds, 'condition_vocab', None) or ['unknown']
        n_condition_classes = int(len(condition_vocab))
        condition_aux_enabled = bool(getattr(args, "condition_aux", False))
        head = MultiTaskHead(
            in_features=embedding_dim,
            n_fault_classes=4,
            n_condition_classes=n_condition_classes,
            use_condition_head=condition_aux_enabled,
            dropout=args.head_dropout,
        ).to(device)
        pos_weight_value = estimate_pos_weight_from_loader(train_loader)
        pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        criterion = {
            'risk': nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight_tensor),
            'fault': nn.CrossEntropyLoss(reduction='none'),
            'condition': nn.CrossEntropyLoss() if condition_aux_enabled else None,
        }
        print(
            'multi loss weights: '
            f"risk={args.loss_w_risk}, fault={args.loss_w_fault}, "
            f"condition={args.loss_w_condition} (enabled={condition_aux_enabled})"
        )
        print(
            "multi fault extras: "
            f"agg_mode={str(args.fault_agg_mode)}, "
            f"chunk_size={int(args.fault_agg_chunk_size)}, "
            f"subgroup_balance={bool(args.fault_subgroup_balance)}, "
            f"consistency_w={float(args.fault_consistency_w):.4f}"
        )
        if args.fault_subgroup_balance:
            subgroup_weight_map = getattr(sample_ds, "fault_subgroup_weight_map", {}) or {}
            print(f"multi fault subgroup groups(train-only): {len(subgroup_weight_map)}")
        print(f"multi risk pos_weight(train-only): {pos_weight_value:.4f}")
        train_fn = train_one_epoch_multi
        eval_fn = evaluate_multi
    else:  # arcface
        all_labels = []
        for _, y in train_loader:
            all_labels.append(y)
        num_classes = torch.cat(all_labels).unique().numel()

        if num_classes < 2:
            raise ValueError(f"ArcFace task needs >=2 classes, got {num_classes}")

        head = ArcMarginProduct(in_features=embedding_dim, out_features=num_classes, s=30.0, m=0.5).to(device)
        criterion = nn.CrossEntropyLoss()
        train_fn = train_one_epoch_arcface
        eval_fn = evaluate_arcface

    expected_init_signature = build_model_head_signature(
        task=str(args.task),
        model_scale=str(args.model_scale),
        embedding_dim=int(embedding_dim),
        head_dropout=float(args.head_dropout),
        head=head,
        condition_aux=bool(condition_aux_enabled),
    )

    if args.init_checkpoint_dir:
        effective_init_mode = "backbone_only" if args.init_backbone_only else str(args.init_mode)
        load_init_checkpoint(
            backbone=backbone,
            head=head,
            init_checkpoint_dir=str(args.init_checkpoint_dir),
            task=str(args.task),
            data_source=str(args.data_source),
            init_mode=effective_init_mode,
            device=device,
            expected_signature=expected_init_signature,
            contract_warnings=contract_warnings,
        )
        task_contract = build_task_contract(args=args, warnings=contract_warnings)
        save_task_contract(task_contract_path=task_contract_path, contract=task_contract)

    if args.freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False
        print("宸插喕缁?backbone锛屼粎璁?粌浠诲姟 head")

    trainable_backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    trainable_head_params = [p for p in head.parameters() if p.requires_grad]
    param_groups = trainable_backbone_params + trainable_head_params
    if len(param_groups) == 0:
        raise RuntimeError("鏃犲彲璁?粌鍙傛暟锛岃?妫?鏌?freeze 閰嶇疆")
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            param_groups,
            lr=lr,
            weight_decay=args.weight_decay,
        )

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=args.min_lr
        )
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=args.min_lr
        )

    best_val_metric = float('inf') if args.task in ['hi', 'risk', 'multi'] else 0.0
    best_risk_threshold = float(args.risk_threshold)
    best_risk_direction = forced_risk_direction or "normal"
    no_improve_epochs = 0
    os.makedirs(ckpt_out_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # 浠呰瘎浼帮細鍔犺浇 checkpoint锛屼粎鍦ㄦ祴璇曢泦涓婅瘎浼板悗閫?鍑?
    if args.eval_only:
        ckpt_dir = Path(args.checkpoint_dir)
        backbone_path = ckpt_dir / "backbone.pth"
        head_path = ckpt_dir / get_head_checkpoint_name(args.task)
        if not backbone_path.exists() or not head_path.exists():
            print(f"鏈?壘鍒?checkpoint: {backbone_path} 鎴?{head_path}")
            return
        # 鍏堝姞杞藉埌 CPU 鍐?to(device)锛屽吋瀹?dml/xpu 绛?
        backbone.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True))
        head.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True))
        backbone.to(device)
        head.to(device)
        if args.task == "risk":
            th_path = ckpt_dir.parent / "outputs" / "risk_threshold.txt"
            if th_path.exists():
                try:
                    best_risk_threshold = float(th_path.read_text(encoding="utf-8").strip())
                    print(f"浠庡綊妗ｈ?鍙栭?闄╅槇鍊? {best_risk_threshold:.4f}")
                except ValueError:
                    print(f"椋庨櫓闃堝?兼枃浠惰В鏋愬け璐ワ紝缁х画浣跨敤 --risk_threshold={best_risk_threshold:.4f}")
            dir_path = ckpt_dir.parent / "outputs" / "risk_score_direction.txt"
            if dir_path.exists():
                d_text = dir_path.read_text(encoding="utf-8").strip().lower()
                if d_text in ("normal", "inverted"):
                    best_risk_direction = d_text
                    print(f"浠庡綊妗ｈ?鍙栭?闄╂柟鍚? {best_risk_direction}")
            if forced_risk_direction in ("normal", "inverted"):
                best_risk_direction = forced_risk_direction
                print(f"浣跨敤鍥哄畾椋庨櫓鏂瑰悜: {best_risk_direction}")
            if args.calibrate_threshold or args.calibrate_sign:
                val_loss_tmp, _, val_preds_tmp, val_targets_tmp, _, _, _ = eval_fn(
                    backbone, head, criterion, val_loader, device, threshold=best_risk_threshold
                )
                cal = calibrate_risk_with_config(
                    targets=val_targets_tmp,
                    probs=val_preds_tmp,
                    default_threshold=best_risk_threshold,
                )
                best_risk_threshold = float(cal["threshold"])
                best_risk_direction = str(cal["direction"])
                print(
                    f"楠岃瘉闆嗗悗澶勭悊鏍″噯: direction={best_risk_direction}, "
                    f"threshold={best_risk_threshold:.4f}, score={cal.get('score', 0.0):.4f}"
                )
        # 蹇??熼獙璇侊細浠呯敤娴嬭瘯闆嗗墠 N 涓?牱鏈?紝fast_eval 鏃剁敤澶?batch 鍑忓皯杩?唬
        if args.task == "multi":
            th_path = ckpt_dir.parent / "outputs" / "risk_threshold.txt"
            if th_path.exists():
                try:
                    best_risk_threshold = float(th_path.read_text(encoding="utf-8").strip())
                    print(f"Load archived risk threshold: {best_risk_threshold:.4f}")
                except ValueError:
                    print(f"Risk threshold parse failed, keep --risk_threshold={best_risk_threshold:.4f}")
            dir_path = ckpt_dir.parent / "outputs" / "risk_score_direction.txt"
            if dir_path.exists():
                d_text = dir_path.read_text(encoding="utf-8").strip().lower()
                if d_text in ("normal", "inverted"):
                    best_risk_direction = d_text
                    print(f"Load archived risk direction: {best_risk_direction}")
            if forced_risk_direction in ("normal", "inverted"):
                best_risk_direction = forced_risk_direction
                print(f"Use forced risk direction: {best_risk_direction}")
            if args.calibrate_threshold or args.calibrate_sign:
                val_eval_tmp = eval_fn(
                    backbone=backbone,
                    head=head,
                    loss_fns=criterion,
                    loss_weights={
                        "risk": float(args.loss_w_risk),
                        "fault": float(args.loss_w_fault),
                        "condition": float(args.loss_w_condition),
                    },
                    dataloader=val_loader,
                    device=device,
                    risk_threshold=best_risk_threshold,
                )
                cal = calibrate_risk_with_config(
                    targets=val_eval_tmp["risk_targets"],
                    probs=val_eval_tmp["risk_probs"],
                    default_threshold=best_risk_threshold,
                )
                best_risk_threshold = float(cal["threshold"])
                best_risk_direction = str(cal["direction"])
                print(
                    f"Val calibration (multi): direction={best_risk_direction}, "
                    f"threshold={best_risk_threshold:.4f}, score={cal.get('score', 0.0):.4f}"
                )

        if getattr(args, "max_test_samples", None) and args.max_test_samples > 0:
            from torch.utils.data import Subset
            n = min(args.max_test_samples, len(test_loader.dataset))
            subset = Subset(test_loader.dataset, range(n))
            eval_batch_size = 32 if getattr(args, "fast_eval", False) else test_loader.batch_size
            test_loader = DataLoader(
                subset,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=getattr(args, "workers", 0),
                collate_fn=getattr(test_loader, "collate_fn", None),
            )
            print(f"蹇??熼獙璇? 浠呬娇鐢ㄦ祴璇曢泦鍓?{n} 涓?牱鏈? batch_size={eval_batch_size}")
        print("\n" + "=" * 80)
        print("娴嬭瘯闆嗚瘎浼?(浠呮祴璇曢泦锛屾棤璁?粌/楠岃瘉)")
        print("=" * 80)
        if args.task == 'hi':
            test_loss, test_mae, test_preds, test_targets, test_meta = eval_fn(
                backbone, head, criterion, test_loader, device
            )
            test_rmse = np.sqrt(np.mean((test_preds - test_targets) ** 2))
            print(f"Test Loss: {test_loss:.4f} | Test MAE: {test_mae:.4f} | Test RMSE: {test_rmse:.4f}")
            if not (getattr(args, "max_test_samples", None) and args.max_test_samples > 0):
                plot_hi_predictions(test_preds, test_targets, test_meta, str(plots_dir))
        elif args.task == 'risk':
            print(f"浣跨敤椋庨櫓闃堝?? {best_risk_threshold:.4f} | 鏂瑰悜: {best_risk_direction}")
            test_loss, test_acc, test_preds, test_targets, test_meta, test_auc, test_pr_auc = eval_fn(
                backbone, head, criterion, test_loader, device, threshold=best_risk_threshold
            )
            test_scores = apply_risk_direction(test_preds, best_risk_direction)
            m = compute_binary_metrics(test_scores, test_targets, threshold=best_risk_threshold)
            print(
                f"Test Loss: {test_loss:.4f} | Test Acc: {m.get('acc', 0.0):.4f} | "
                f"Test AUC: {m.get('auc', 0.0):.4f} | Test PR-AUC: {m.get('pr_auc', 0.0):.4f}"
            )
            if not (getattr(args, "max_test_samples", None) and args.max_test_samples > 0):
                plot_risk_predictions(test_scores, test_targets, test_meta, str(plots_dir))
                save_risk_predictions_csv(
                    risk_pred_path, test_scores, test_targets, test_meta, threshold=best_risk_threshold
                )
                save_risk_condition_metrics_csv(
                    risk_cond_metrics_path, test_scores, test_targets, test_meta, threshold=best_risk_threshold
                )
                save_risk_condition_metrics_csv(
                    per_condition_metrics_path, test_scores, test_targets, test_meta, threshold=best_risk_threshold
                )
                m["test_loss"] = test_loss
                (outputs_dir / "risk_threshold.txt").write_text(
                    f"{best_risk_threshold:.6f}\n", encoding="utf-8"
                )
                risk_score_direction_path.write_text(f"{best_risk_direction}\n", encoding="utf-8")
                save_metrics_csv(metrics_path, m)
                save_metrics_csv(overall_metrics_path, m)
                save_risk_domain_metrics_csv(
                    risk_domain_metrics_path,
                    [{
                        "domain_id": args.data_source,
                        "n_samples": len(test_targets),
                        "acc": m.get("acc", 0.0),
                        "auc": m.get("auc", 0.0),
                        "pr_auc": m.get("pr_auc", 0.0),
                        "balanced_acc": m.get("balanced_acc", 0.0),
                        "f1": m.get("f1", 0.0),
                        "normal_recall": m.get("normal_recall", 0.0),
                    }],
                )
                save_risk_domain_metrics_csv(
                    per_domain_metrics_path,
                    [{
                        "domain_id": args.data_source,
                        "n_samples": len(test_targets),
                        "acc": m.get("acc", 0.0),
                        "auc": m.get("auc", 0.0),
                        "pr_auc": m.get("pr_auc", 0.0),
                        "balanced_acc": m.get("balanced_acc", 0.0),
                        "f1": m.get("f1", 0.0),
                        "normal_recall": m.get("normal_recall", 0.0),
                    }],
                )
        elif args.task == "multi":
            print(f"Use risk threshold={best_risk_threshold:.4f} | direction={best_risk_direction}")
            test_eval = eval_fn(
                backbone=backbone,
                head=head,
                loss_fns=criterion,
                loss_weights={
                    "risk": float(args.loss_w_risk),
                    "fault": float(args.loss_w_fault),
                    "condition": float(args.loss_w_condition),
                },
                dataloader=test_loader,
                device=device,
                risk_threshold=best_risk_threshold,
                fault_agg_mode=str(args.fault_agg_mode),
            )
            test_scores = apply_risk_direction(test_eval["risk_probs"], best_risk_direction)
            risk_m = compute_binary_metrics(
                test_scores, test_eval["risk_targets"], threshold=best_risk_threshold
            )
            fault_m = compute_fault_metrics(
                test_eval["fault_logits"],
                test_eval["fault_targets"],
                test_eval.get("meta"),
                fault_agg_mode=str(args.fault_agg_mode),
            )
            cond_m = compute_multiclass_metrics(
                test_eval["condition_logits"], test_eval["condition_targets"]
            )
            summary = build_multi_summary_metrics(
                test_loss=float(test_eval["loss"]),
                risk_metrics=risk_m,
                fault_metrics=fault_m,
                condition_metrics=cond_m,
                condition_eval_mode=multi_condition_eval_mode,
                condition_enabled=bool(test_eval.get("condition_enabled", False)),
            )
            print(
                f"Test Loss: {summary['test_loss']:.4f} | "
                f"Risk AUC: {summary['risk_auc']:.4f} | "
                f"Fault F1[{summary.get('fault_eval_level', 'window')}]: {summary['fault_macro_f1']:.4f}"
            )
            save_metrics_csv(overall_metrics_path, summary)
            save_metrics_csv(metrics_path, summary)
            risk_only = dict(risk_m)
            risk_only["test_loss"] = float(test_eval["loss_risk"])
            save_metrics_csv(risk_metrics_path, risk_only)
            save_multiclass_metrics_csv(fault_metrics_path, fault_m)
            if bool(test_eval.get("condition_enabled", False)):
                save_multiclass_metrics_csv(condition_metrics_path, cond_m)
            save_risk_condition_metrics_csv(
                per_condition_metrics_path,
                test_scores,
                test_eval["risk_targets"],
                test_eval["meta"],
                threshold=best_risk_threshold,
            )
            (outputs_dir / "risk_threshold.txt").write_text(
                f"{best_risk_threshold:.6f}\n", encoding="utf-8"
            )
            risk_score_direction_path.write_text(f"{best_risk_direction}\n", encoding="utf-8")
        else:
            test_loss, test_acc = eval_fn(backbone, head, criterion, test_loader, device)
            print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
        return

    # 娣峰悎绮惧害锛堜粎 CUDA锛?
    use_amp = getattr(args, "amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler() if use_amp else None
    if use_amp:
        print("浣跨敤娣峰悎绮惧害 (AMP) 璁?粌")
    print(f"浼樺寲鍣? {args.optimizer}, weight_decay={args.weight_decay}")
    print(f"璋冨害鍣? {args.scheduler}, min_lr={args.min_lr}")
    if args.early_stop_patience > 0:
        print(
            f"鏃╁仠: patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta}"
        )

    # 璁?粌寰?幆
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch [{epoch}/{epochs}]")
        batch_sampler = getattr(train_loader, "batch_sampler", None)
        if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)

        if args.task == "multi":
            loss_weights = {
                "risk": float(args.loss_w_risk),
                "fault": float(args.loss_w_fault),
                "condition": float(args.loss_w_condition),
            }
            train_loss, train_metrics = train_fn(
                backbone=backbone,
                head=head,
                optimizer=optimizer,
                loss_fns=criterion,
                loss_weights=loss_weights,
                dataloader=train_loader,
                device=device,
                use_amp=use_amp,
                scaler=scaler,
                fault_consistency_w=float(args.fault_consistency_w),
                fault_agg_mode=str(args.fault_agg_mode),
            )
        else:
            train_loss, train_metric = train_fn(
                backbone, head, optimizer, criterion, train_loader, device,
                use_amp=use_amp, scaler=scaler,
            )
        candidate_risk_threshold = best_risk_threshold
        candidate_risk_direction = best_risk_direction

        if args.task == 'hi':
            val_loss, val_metric, val_preds, val_targets, val_meta = eval_fn(
                backbone, head, criterion, val_loader, device
            )
            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val MAE: {val_metric:.4f}"
            )
            metric_name = "MAE"
        elif args.task == 'risk':
            val_loss, val_acc, val_preds, val_targets, val_meta, val_auc, val_pr_auc = eval_fn(
                backbone, head, criterion, val_loader, device, threshold=best_risk_threshold
            )
            if args.calibrate_threshold or args.calibrate_sign:
                cal = calibrate_risk_with_config(
                    targets=val_targets,
                    probs=val_preds,
                    default_threshold=best_risk_threshold,
                )
                candidate_risk_threshold = float(cal["threshold"])
                candidate_risk_direction = str(cal["direction"])
            val_scores = apply_risk_direction(val_preds, candidate_risk_direction)
            val_metrics = compute_binary_metrics(
                val_scores, val_targets, threshold=candidate_risk_threshold
            )
            print(
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_metric:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                f"Val AUC(raw): {val_auc:.4f} | Val AUC(cal): {val_metrics.get('auc', 0.0):.4f} | "
                f"Val PR-AUC(cal): {val_metrics.get('pr_auc', 0.0):.4f} | "
                f"dir={candidate_risk_direction} th={candidate_risk_threshold:.4f}"
            )
            val_metric = 1.0 - float(val_metrics.get("auc", 0.0))  # ????
            metric_name = "AUC"
        elif args.task == 'multi':
            val_eval = eval_fn(
                backbone=backbone,
                head=head,
                loss_fns=criterion,
                loss_weights={
                    "risk": float(args.loss_w_risk),
                    "fault": float(args.loss_w_fault),
                    "condition": float(args.loss_w_condition),
                },
                dataloader=val_loader,
                device=device,
                risk_threshold=best_risk_threshold,
                fault_agg_mode=str(args.fault_agg_mode),
            )
            val_preds = val_eval["risk_probs"]
            val_targets = val_eval["risk_targets"]
            if args.calibrate_threshold or args.calibrate_sign:
                cal = calibrate_risk_with_config(
                    targets=val_targets,
                    probs=val_preds,
                    default_threshold=best_risk_threshold,
                )
                candidate_risk_threshold = float(cal["threshold"])
                candidate_risk_direction = str(cal["direction"])
            val_scores = apply_risk_direction(val_preds, candidate_risk_direction)
            risk_val_metrics = compute_binary_metrics(
                val_scores, val_targets, threshold=candidate_risk_threshold
            )
            fault_val_metrics = compute_fault_metrics(
                val_eval["fault_logits"],
                val_eval["fault_targets"],
                val_eval.get("meta"),
                fault_agg_mode=str(args.fault_agg_mode),
            )
            cond_val_metrics = compute_multiclass_metrics(
                val_eval["condition_logits"], val_eval["condition_targets"]
            )
            cond_enabled_eval = bool(val_eval.get("condition_enabled", False))
            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Risk/Fault Train Acc: {train_metrics.get('risk_acc', 0.0):.4f}/"
                f"{train_metrics.get('fault_acc', 0.0):.4f} | "
                f"Val Loss: {val_eval['loss']:.4f} | "
                f"Val Risk AUC: {risk_val_metrics.get('auc', 0.0):.4f} | "
                f"Val Fault F1[{fault_val_metrics.get('eval_level', 'window')}]: {fault_val_metrics.get('macro_f1', 0.0):.4f} | "
                f"dir={candidate_risk_direction} th={candidate_risk_threshold:.4f}"
            )
            score_terms = [
                float(risk_val_metrics.get("auc", 0.0)),
                float(fault_val_metrics.get("macro_f1", 0.0)),
            ]
            if cond_enabled_eval and multi_condition_eval_mode == "closed_set":
                score_terms.append(float(cond_val_metrics.get("macro_f1", 0.0)))
            score = sum(score_terms) / max(1, len(score_terms))
            val_metric = 1.0 - score
            val_loss = float(val_eval["loss"])
            metric_name = (
                "Composite"
                if cond_enabled_eval and multi_condition_eval_mode == "closed_set"
                else "RiskFaultComposite"
            )
        else:  # arcface
            val_loss, val_metric = eval_fn(
                backbone, head, criterion, val_loader, device
            )
            print(
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_metric:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_metric:.4f}"
            )
            metric_name = "Acc"

        # 淇濆瓨鏈?浼樻ā鍨?
        is_best = False
        improved = False
        if args.task in ['hi', 'risk', 'multi']:
            if val_metric < (best_val_metric - args.early_stop_min_delta):
                best_val_metric = val_metric
                is_best = True
                improved = True
        else:
            if val_metric > (best_val_metric + args.early_stop_min_delta):
                best_val_metric = val_metric
                is_best = True
                improved = True
        
        if is_best:
            if args.task in ("risk", "multi"):
                best_risk_threshold = float(candidate_risk_threshold)
                best_risk_direction = str(candidate_risk_direction)
                print(
                    f"  -> Calibrated risk postprocess: "
                    f"direction={best_risk_direction}, threshold={best_risk_threshold:.4f}"
                )
            torch.save(backbone.state_dict(), ckpt_out_dir / "backbone.pth")
            torch.save(head.state_dict(), ckpt_out_dir / get_head_checkpoint_name(args.task))
            manifest = build_checkpoint_manifest(
                run_name=run_name,
                task=str(args.task),
                data_source=str(args.data_source),
                model_scale=str(args.model_scale),
                embedding_dim=int(embedding_dim),
                head_dropout=float(args.head_dropout),
                head=head,
                condition_aux=bool(condition_aux_enabled),
            )
            save_checkpoint_manifest(ckpt_out_dir / "manifest.json", manifest)
            if args.task in ("risk", "multi"):
                best_display_metric = 1.0 - best_val_metric
            else:
                best_display_metric = best_val_metric
            print(f"  -> New best model saved (Val {metric_name}: {best_display_metric:.4f})")
            if args.task in ("risk", "multi"):
                (outputs_dir / "risk_threshold.txt").write_text(
                    f"{best_risk_threshold:.6f}\n", encoding="utf-8"
                )
                risk_score_direction_path.write_text(
                    f"{best_risk_direction}\n", encoding="utf-8"
                )

        # 瀛︿範鐜囪皟搴︼紙plateau 鐢ㄩ獙璇佹崯澶憋紝鍏朵綑鎸?epoch锛?
        if scheduler is not None:
            if args.scheduler == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  -> LR: {current_lr:.6e}")

        # 鏃╁仠
        if improved:
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
                print(
                    f"瑙﹀彂鏃╁仠: 杩炵画 {no_improve_epochs} 涓?epoch 鏃犳樉钁楁彁鍗囷紝鍋滄?璁?粌銆?"
                )
                break

    # 缁熶竴鐢ㄦ渶浣?checkpoint 鍋氭渶缁堟祴璇曪紝閬垮厤鏈?鍚庝竴杞?洖閫?
    best_backbone = ckpt_out_dir / "backbone.pth"
    best_head = ckpt_out_dir / get_head_checkpoint_name(args.task)
    if best_backbone.exists() and best_head.exists():
        backbone.load_state_dict(torch.load(best_backbone, map_location="cpu", weights_only=True))
        head.load_state_dict(torch.load(best_head, map_location="cpu", weights_only=True))
        backbone.to(device)
        head.to(device)
        print("宸插姞杞芥渶浣?checkpoint 杩涜?鏈?缁堟祴璇曘??")

    # 娴嬭瘯闆嗚瘎浼?
    print("\n" + "=" * 80)
    print("娴嬭瘯闆嗚瘎浼?")
    print("=" * 80)
    
    if args.task == 'hi':
        test_loss, test_mae, test_preds, test_targets, test_meta = eval_fn(
            backbone, head, criterion, test_loader, device
        )
        test_rmse = np.sqrt(np.mean((test_preds - test_targets) ** 2))
        print(f"Test Loss: {test_loss:.4f} | Test MAE: {test_mae:.4f} | Test RMSE: {test_rmse:.4f}")
        
        # 缁樺浘
        plot_hi_predictions(test_preds, test_targets, test_meta, str(plots_dir))
        
        # 淇濆瓨鎸囨爣
        _metrics = {
            "test_loss": test_loss,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
        }
        save_metrics_csv(metrics_path, _metrics)
        save_metrics_csv(overall_metrics_path, _metrics)
    
    elif args.task == 'risk':
        print(f"鏈?缁堥?闄╅槇鍊? {best_risk_threshold:.4f} | 鏂瑰悜: {best_risk_direction}")
        test_loss, test_acc, test_preds, test_targets, test_meta, test_auc, test_pr_auc = eval_fn(
            backbone, head, criterion, test_loader, device, threshold=best_risk_threshold
        )
        test_scores = apply_risk_direction(test_preds, best_risk_direction)
        risk_metrics = compute_binary_metrics(test_scores, test_targets, threshold=best_risk_threshold)
        print(
            f"Test Loss: {test_loss:.4f} | Test Acc: {risk_metrics.get('acc', 0.0):.4f} | "
            f"Test AUC: {risk_metrics.get('auc', 0.0):.4f} | Test PR-AUC: {risk_metrics.get('pr_auc', 0.0):.4f}"
        )
        
        # 缁樺浘
        plot_risk_predictions(test_scores, test_targets, test_meta, str(plots_dir))
        save_risk_predictions_csv(
            risk_pred_path, test_scores, test_targets, test_meta, threshold=best_risk_threshold
        )
        save_risk_condition_metrics_csv(
            risk_cond_metrics_path, test_scores, test_targets, test_meta, threshold=best_risk_threshold
        )
        save_risk_condition_metrics_csv(
            per_condition_metrics_path, test_scores, test_targets, test_meta, threshold=best_risk_threshold
        )
        risk_metrics["test_loss"] = test_loss
        risk_score_direction_path.write_text(f"{best_risk_direction}\n", encoding="utf-8")
        # 淇濆瓨鎸囨爣
        save_metrics_csv(metrics_path, risk_metrics)
        save_metrics_csv(overall_metrics_path, risk_metrics)

        domain_rows = [{
            "domain_id": args.data_source,
            "n_samples": len(test_targets),
            "acc": risk_metrics.get("acc", 0.0),
            "auc": risk_metrics.get("auc", 0.0),
            "pr_auc": risk_metrics.get("pr_auc", 0.0),
            "balanced_acc": risk_metrics.get("balanced_acc", 0.0),
            "f1": risk_metrics.get("f1", 0.0),
            "normal_recall": risk_metrics.get("normal_recall", 0.0),
        }]

        if args.eval_protocol == "leave_one_domain_out" and args.test_domain == "cwru" and args.data_source != "cwru":
            try:
                cwru_train_loader, cwru_val_loader, cwru_test_loader = get_dataloaders(
                    batch_size=batch_size,
                    split_ratio=split_ratio,
                    base_dir=args.base_dir,
                    split_mode="random",
                    master_labels_path=args.master_labels_path,
                    label_source_policy=args.label_source_policy,
                    label_version=args.label_version,
                    risk_semantics=args.risk_semantics,
                    num_workers=workers,
                    seed=args.seed,
                    cwru_input_mode=args.cwru_input_mode,
                    cwru_harmonic_orders=tuple(int(x) for x in args.cwru_harmonic_orders),
                    cwru_harmonic_bandwidth_hz=float(args.cwru_harmonic_bandwidth_hz),
                )
                cwru_loss, cwru_acc, cwru_preds, cwru_targets, _, _, _ = evaluate_binary(
                    backbone, head, criterion, cwru_test_loader, device, threshold=best_risk_threshold
                )
                cwru_scores = apply_risk_direction(cwru_preds, best_risk_direction)
                cwru_metrics = compute_binary_metrics(cwru_scores, cwru_targets, threshold=best_risk_threshold)
                cwru_metrics["test_loss"] = cwru_loss
                domain_rows.append({
                    "domain_id": "cwru",
                    "n_samples": len(cwru_targets),
                    "acc": cwru_metrics.get("acc", 0.0),
                    "auc": cwru_metrics.get("auc", 0.0),
                    "pr_auc": cwru_metrics.get("pr_auc", 0.0),
                    "balanced_acc": cwru_metrics.get("balanced_acc", 0.0),
                    "f1": cwru_metrics.get("f1", 0.0),
                    "normal_recall": cwru_metrics.get("normal_recall", 0.0),
                })
                print(
                    f"[Leave-One-Domain] CWRU Test | Loss: {cwru_loss:.4f} | "
                    f"AUC: {cwru_metrics.get('auc', 0.0):.4f} | "
                    f"BalancedAcc: {cwru_metrics.get('balanced_acc', 0.0):.4f} | "
                    f"NormalRecall: {cwru_metrics.get('normal_recall', 0.0):.4f}"
                )
            except Exception as e:
                print(f"璺ㄥ煙璇勪及(CWRU)璺宠繃: {e}")

        save_risk_domain_metrics_csv(risk_domain_metrics_path, domain_rows)
        save_risk_domain_metrics_csv(per_domain_metrics_path, domain_rows)
    
    elif args.task == "multi":
        print(f"Final risk threshold: {best_risk_threshold:.4f} | direction: {best_risk_direction}")
        test_eval = eval_fn(
            backbone=backbone,
            head=head,
            loss_fns=criterion,
            loss_weights={
                "risk": float(args.loss_w_risk),
                "fault": float(args.loss_w_fault),
                "condition": float(args.loss_w_condition),
            },
            dataloader=test_loader,
            device=device,
            risk_threshold=best_risk_threshold,
            fault_agg_mode=str(args.fault_agg_mode),
        )
        test_scores = apply_risk_direction(test_eval["risk_probs"], best_risk_direction)
        risk_metrics = compute_binary_metrics(
            test_scores, test_eval["risk_targets"], threshold=best_risk_threshold
        )
        fault_metrics = compute_fault_metrics(
            test_eval["fault_logits"],
            test_eval["fault_targets"],
            test_eval.get("meta"),
            fault_agg_mode=str(args.fault_agg_mode),
        )
        condition_metrics = compute_multiclass_metrics(
            test_eval["condition_logits"], test_eval["condition_targets"]
        )
        summary_metrics = build_multi_summary_metrics(
            test_loss=float(test_eval["loss"]),
            risk_metrics=risk_metrics,
            fault_metrics=fault_metrics,
            condition_metrics=condition_metrics,
            condition_eval_mode=multi_condition_eval_mode,
            condition_enabled=bool(test_eval.get("condition_enabled", False)),
        )
        print(
            f"Test Loss: {summary_metrics['test_loss']:.4f} | "
            f"Risk AUC: {summary_metrics['risk_auc']:.4f} | "
            f"Fault F1[{summary_metrics.get('fault_eval_level', 'window')}]: {summary_metrics['fault_macro_f1']:.4f}"
        )
        save_metrics_csv(metrics_path, summary_metrics)
        save_metrics_csv(overall_metrics_path, summary_metrics)
        risk_only_metrics = dict(risk_metrics)
        risk_only_metrics["test_loss"] = float(test_eval["loss_risk"])
        save_metrics_csv(risk_metrics_path, risk_only_metrics)
        save_multiclass_metrics_csv(fault_metrics_path, fault_metrics)
        if bool(test_eval.get("condition_enabled", False)):
            save_multiclass_metrics_csv(condition_metrics_path, condition_metrics)
        save_risk_condition_metrics_csv(
            per_condition_metrics_path,
            test_scores,
            test_eval["risk_targets"],
            test_eval["meta"],
            threshold=best_risk_threshold,
        )
        (outputs_dir / "risk_threshold.txt").write_text(
            f"{best_risk_threshold:.6f}\n", encoding="utf-8"
        )
        risk_score_direction_path.write_text(f"{best_risk_direction}\n", encoding="utf-8")

    else:  # arcface
        test_loss, test_acc = eval_fn(
            backbone, head, criterion, test_loader, device
        )
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
        _metrics = {
            "test_loss": test_loss,
            "test_acc": test_acc,
        }
        save_metrics_csv(metrics_path, _metrics)
        save_metrics_csv(overall_metrics_path, _metrics)
        # 杈撳嚭绫诲埆 id 涓庡彲璇诲悕瀵瑰簲
        n_cls = getattr(head, "out_features", None)
        if n_cls is not None:
            names = [CLASS_ID_TO_NAME.get(i, str(i)) for i in range(n_cls)]
            print(f"绫诲埆鏄犲皠: {', '.join(f'{i}={names[i]}' for i in range(n_cls))}")

    # 褰掓。瀹屾暣鎬ф?鏌ワ細纭?繚鍏抽敭浜х墿瀛樺湪
    if not args.no_archive:
        required_paths = [
            ckpt_out_dir / "backbone.pth",
            ckpt_out_dir / get_head_checkpoint_name(args.task),
            outputs_dir / "metrics.csv",
            outputs_dir / "overall_metrics.csv",
            outputs_dir / "splits",
            plots_dir,
        ]
        if args.task == "risk":
            required_paths.append(outputs_dir / "risk_condition_metrics.csv")
            required_paths.append(outputs_dir / "risk_domain_metrics.csv")
            required_paths.append(outputs_dir / "per_condition_metrics.csv")
            required_paths.append(outputs_dir / "per_domain_metrics.csv")
            required_paths.append(outputs_dir / "risk_score_direction.txt")
        if args.task == "multi":
            required_paths.append(outputs_dir / "risk_metrics.csv")
            required_paths.append(outputs_dir / "fault_metrics.csv")
            if bool(getattr(args, "condition_aux", False)):
                required_paths.append(outputs_dir / "condition_metrics.csv")
            required_paths.append(outputs_dir / "per_condition_metrics.csv")
            required_paths.append(outputs_dir / "risk_score_direction.txt")
        missing = [str(p) for p in required_paths if not p.exists()]
        if missing:
            print("璀﹀憡: 褰掓。瀛樺湪缂哄け椤?")
            for m in missing:
                print(f"  - {m}")
        else:
            print("褰掓。妫?鏌ラ?氳繃锛歝heckpoints / plots / splits 宸茬敓鎴愩??")


if __name__ == "__main__":
    main()


