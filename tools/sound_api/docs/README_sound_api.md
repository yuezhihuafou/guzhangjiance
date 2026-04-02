# sound_api 故障排查

## 依赖
```bash
pip install requests pandas tqdm openpyxl
```

## 帮助
```bash
python tools/sound_api/convert_sound_api.py --help
```

## 认证
```bash
set SOUND_API_JSESSIONID=your_session
python tools/sound_api/convert_sound_api.py --audio_file D:\audio\sample.wav
```

或：
```bash
python tools/sound_api/convert_sound_api.py --audio_file D:\audio\sample.wav --jsessionid your_session
```
