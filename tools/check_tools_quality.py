from __future__ import annotations

import subprocess
import sys

CHECKS = [
    ['tools/check_py_compile.py'],
    ['tools/check_docs_command_exists.py'],
]


def main() -> int:
    for check in CHECKS:
        command = [sys.executable, *check]
        print('RUN', ' '.join(command))
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            return result.returncode
    print('all tool quality checks passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
