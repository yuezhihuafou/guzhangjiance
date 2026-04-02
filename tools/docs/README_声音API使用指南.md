# 声音 API 使用指南

## 当前入口
```bash
python tools/sound_api/convert_sound_api.py --help
python tools/sound_api/batch_convert_xjtu.py --help
```

## 单文件
```bash
python tools/sound_api/convert_sound_api.py --audio_file D:\audio\sample.wav --output_root datasets/sound_api --jsessionid <token>
```

## 使用环境变量传 token
```bash
set SOUND_API_JSESSIONID=<token>
python tools/sound_api/convert_sound_api.py --audio_dir D:\audio_dir --output_root datasets/sound_api --write-xlsx
```

## 产物
- `datasets/sound_api/output_json/{bearing_id}`
- `datasets/sound_api/output_xlsx/{bearing_id}`
- `datasets/sound_api/logs/conversion_report.json`
- `datasets/sound_api/cache_npz`（由 `tools/build_sound_api_cache.py` 生成）
