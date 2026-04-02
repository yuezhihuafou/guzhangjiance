# XJTU MC 转换说明

## 脚本映射
- `tools/sound_api/convert_mc_to_wav.py`: MC `.f` -> WAV
- `tools/sound_api/convert_sound_api.py`: WAV -> JSON/XLSX
- `tools/sound_api/batch_convert_xjtu.py`: 两步串联

## 分步执行
```bash
python tools/sound_api/convert_mc_to_wav.py
set SOUND_API_JSESSIONID=your_session
python tools/sound_api/convert_sound_api.py --audio_dir D:\guzhangjiance\datasets\output_xjtu_mc\wav_files --output_root datasets/sound_api --write-xlsx
```

## 一次执行
```bash
python tools/sound_api/batch_convert_xjtu.py
```

## 认证
JSESSIONID 只通过 `--jsessionid` 或环境变量传入，不再在 `DEFAULT_API_CONFIG` 中保留 live token。
