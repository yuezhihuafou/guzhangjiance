from __future__ import annotations

import argparse
import os
import py_compile
import sys
from pathlib import Path


def iter_python_files(root: Path):
    for path in sorted(root.rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        yield path


def main() -> int:
    parser = argparse.ArgumentParser(description='Compile Python files under tools/')
    parser.add_argument('--root', default='tools', help='Root directory to scan')
    args = parser.parse_args()

    root = Path(args.root)
    failures = []
    for path in iter_python_files(root):
        try:
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:
            failures.append((path, exc))

    if failures:
        for path, exc in failures:
            print(f'FAIL {path}: {exc}')
        print(f'py_compile failed for {len(failures)} file(s)')
        return 1

    print(f'py_compile passed for {sum(1 for _ in iter_python_files(root))} file(s)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
