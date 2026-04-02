# XJTU 声音链路快速开始

## 1. 小样本验证
```bash
cd D:\guzhangjiance
python tools/sound_api/test_xjtu_conversion.py
```

## 2. MC 转 WAV
```bash
cd D:\guzhangjiance
python tools/sound_api/convert_mc_to_wav.py
```

## 3. WAV 调 API
```bash
set SOUND_API_JSESSIONID=your_session
python tools/sound_api/convert_sound_api.py --audio_dir D:\guzhangjiance\datasets\output_xjtu_mc\wav_files --output_root datasets/sound_api --write-xlsx
```

## 4. 一次跑完整流程
```bash
cd D:\guzhangjiance
python tools/sound_api/batch_convert_xjtu.py
```
