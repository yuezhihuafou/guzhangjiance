# Tools Docs Index

This directory contains the maintained docs for the `tools/` workflow. Use
these notes as helper docs only; the owner-facing project entrypoint is the
root [README.md](../../README.md).

## Current Tool Docs

1. [README_数据转换使用指南.md](./README_数据转换使用指南.md)
   - Dataset conversion and preprocessing helpers.
   - CWRU / XJTU data preparation notes.

2. [README_声音API使用指南.md](./README_声音API使用指南.md)
   - Current sound API conversion usage.
   - Single-file and batch conversion examples.

3. [README_sound_api.md](./README_sound_api.md)
   - Troubleshooting notes for the sound API tools.
   - Environment and dependency checks.

## Maintained Tool Entrypoints

- `tools/sound_api/convert_sound_api.py`
- `tools/sound_api/batch_convert_xjtu.py`
- `tools/build_sound_api_cache.py`
- `tools/load_cwru.py`
- `tools/load_xjtu.py`

## Notes

- Prefer the checked-in CLI entrypoints above instead of ad hoc historical
  commands copied from old notes.
