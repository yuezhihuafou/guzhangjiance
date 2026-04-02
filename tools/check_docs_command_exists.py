from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

PYTHON_CMD_RE = re.compile(r'(?i)\bpython(?:\.exe)?\s+([^\s`"\']+\.py)')
SKIP_FRAGMENTS = ('/path/to/', '<', 'example', 'your_', '{', '...')


def iter_markdown_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob('*.md')):
        yield path


def normalize_script_token(token: str) -> str:
    token = token.strip().strip('"\'')
    return token.replace('\\', '/')


def candidate_paths(token: str, doc_path: Path, repo_root: Path) -> List[Path]:
    normalized = normalize_script_token(token)
    token_path = Path(normalized)
    candidates = [repo_root / token_path, doc_path.parent / token_path]
    if len(token_path.parts) == 1:
        matches = list((repo_root / 'tools').rglob(token_path.name))
        if len(matches) == 1:
            candidates.append(matches[0])
    unique = []
    seen = set()
    for path in candidates:
        resolved = path.resolve(strict=False)
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    return unique


def should_skip(token: str) -> bool:
    lowered = token.lower()
    return any(fragment in lowered for fragment in SKIP_FRAGMENTS)


def main() -> int:
    parser = argparse.ArgumentParser(description='Check that markdown python commands reference existing scripts')
    parser.add_argument('--root', default='tools', help='Markdown root to scan')
    args = parser.parse_args()

    repo_root = Path.cwd()
    root = Path(args.root)
    failures: List[Tuple[Path, int, str]] = []

    for doc_path in iter_markdown_files(root):
        for line_number, line in enumerate(doc_path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            for match in PYTHON_CMD_RE.finditer(line):
                token = normalize_script_token(match.group(1))
                if should_skip(token):
                    continue
                candidates = candidate_paths(token, doc_path, repo_root)
                if any(path.exists() for path in candidates):
                    continue
                failures.append((doc_path, line_number, token))

    if failures:
        for doc_path, line_number, token in failures:
            print(f'MISSING {doc_path}:{line_number}: python {token}')
        print(f'doc command check failed for {len(failures)} reference(s)')
        return 1

    print('doc command check passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
