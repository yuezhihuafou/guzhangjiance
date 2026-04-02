# sound_api Tools

## Main Scripts
- `convert_sound_api.py`: 音频 -> 声音 API JSON/XLSX。
- `convert_mc_to_wav.py`: XJTU MC `.f` -> WAV。
- `batch_convert_xjtu.py`: MC -> WAV -> API 批处理。
- `verify_mc_pipeline.py`: 校验 MC/WAV/API/cache 流程。
- `test_xjtu_conversion.py`: 小样本自检。

## Quick Start
```bash
python tools/sound_api/convert_sound_api.py --help
python tools/sound_api/convert_mc_to_wav.py
python tools/sound_api/batch_convert_xjtu.py
```

## Auth
通过 `--jsessionid` 或环境变量 `SOUND_API_JSESSIONID` / `JSESSIONID` 传入会话，不要修改源码默认值。
