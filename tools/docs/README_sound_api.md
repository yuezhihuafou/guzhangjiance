# Sound API Troubleshooting

## Dependencies

Install the tool dependencies in the active environment:

```bash
pip install -r requirements.txt
```

Minimal package set if you only need the sound API helpers:

```bash
pip install requests pandas tqdm openpyxl
```

## Current CLI

Use the maintained CLI entrypoint:

```bash
python tools/sound_api/convert_sound_api.py --help
```

Single-file example:

```bash
python tools/sound_api/convert_sound_api.py \
  --audio_file D:\audio\test.wav \
  --output_root datasets/sound_api \
  --jsessionid <token>
```

The tool also supports reading `JSESSIONID` from `SOUND_API_JSESSIONID` or
`JSESSIONID` in the environment.

## Common Checks

Verify the current interpreter:

```bash
python -c "import sys; print(sys.executable)"
```

Verify key imports:

```bash
python -c "import requests, pandas, tqdm, openpyxl; print('ok')"
```

## Common Problems

- `ModuleNotFoundError`
  Install the missing package in the same environment used to run the tool.

- API authentication failure
  Provide `--jsessionid <token>` or set `SOUND_API_JSESSIONID` in the
  environment before running the command.

- Wrong entrypoint
  Use the maintained CLI `tools/sound_api/convert_sound_api.py`.
