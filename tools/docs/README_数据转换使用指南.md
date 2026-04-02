# 数据转换使用指南

本文档对应 `tools/数据库转换.py`。

## CWRU 导出
```bash
python tools/数据库转换.py --dataset_type cwru --cwru_dir datasets/CWRU-dataset-main --output_dir output
```

## XJTU 导出
```bash
python tools/数据库转换.py --dataset_type xjtu --xjtu_dir datasets/xjtu_dataset/XJTU-SY_Bearing_Datasets --output_dir output
```

## 全量导出
```bash
python tools/数据库转换.py --dataset_type both --output_dir output_all
```

## 常用选项
```bash
python tools/数据库转换.py --dataset_type cwru --segment_length 1024 --overlap 0.3 --output_dir output_1024
python tools/数据库转换.py --dataset_type cwru --fault_types IR OR --output_dir output_ir_or
python tools/数据库转换.py --dataset_type both --multi-channel --split_channels --output_dir output_mc
python tools/数据库转换.py --dataset_type both --fft --output_dir output_fft
```

## 产物
- `output/<dataset>/*.f`
- `output/<dataset>/*.json`
- `output/<dataset>/README.md`
