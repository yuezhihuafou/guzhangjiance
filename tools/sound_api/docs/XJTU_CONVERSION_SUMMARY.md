# XJTU 转换脚本摘要

## 当前有效脚本
- `tools/sound_api/convert_mc_to_wav.py`
- `tools/sound_api/convert_sound_api.py`
- `tools/sound_api/batch_convert_xjtu.py`
- `tools/sound_api/test_xjtu_conversion.py`

## 推荐流程
```bash
python tools/sound_api/test_xjtu_conversion.py
python tools/sound_api/convert_mc_to_wav.py
set SOUND_API_JSESSIONID=your_session
python tools/sound_api/convert_sound_api.py --audio_dir D:\guzhangjiance\datasets\output_xjtu_mc\wav_files --output_root datasets/sound_api --write-xlsx
```

## 说明
旧文档里的旧脚本名已经废弃；当前请以上面的脚本名为准。
