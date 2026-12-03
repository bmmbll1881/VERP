"""Check tracked and staged Git files for accidental credential files or secret tokens."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("sk_token", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("gh_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("gh_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
)


def is_forbidden_env_path(rel_path: str) -> bool:
    """Return True if a tracked/staged path is an unexempted env credential file."""
    name = Path(rel_path).name
    if name == ".env.example":
        return False
    return name == ".env" or name.endswith(".env") or ".env." in name


def git_paths(repo_root: Path) -> list[str]:
    """Collect unique tracked and non-deleted staged relative paths."""
    paths: set[str] = set()
    commands = (
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        ["git", "-C", str(repo_root), "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
    )
    for cmd in commands:
        raw = subprocess.check_output(cmd)
        for item in raw.split(b"\x00"):
            if item:
                paths.add(item.decode("utf-8", errors="surrogateescape").replace(os.sep, "/"))
    return sorted(paths)


def scan_text(text: str, rel_path: str) -> list[str]:
    """Return violation messages (without secret values) for any matching line."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                findings.append(f"{rel_path}:{lineno}: matched secret rule '{rule_name}'")
    return findings


def check_repo(repo_root: Path) -> list[str]:
    """Run credential filename and content checks across tracked and staged files."""
    violations: list[str] = []
    for rel_path in git_paths(repo_root):
        if is_forbidden_env_path(rel_path):
            violations.append(f"{rel_path}: forbidden env file tracked or staged")
            continue
        if rel_path == "scripts/check_secrets.py":
            continue
        file_path = repo_root / rel_path
        if not file_path.is_file():
            continue
        data = file_path.read_bytes()
        if b"\x00" in data[:8192]:
            continue
        text = data.decode("utf-8", errors="ignore")
        violations.extend(scan_text(text, rel_path))
    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    violations = check_repo(repo_root)
    if violations:
        for item in violations:
            print(f"[SECRET CHECK FAIL] {item}", file=sys.stderr)
        return 1
    checked_count = len(git_paths(repo_root))
    print(f"[SECRET CHECK OK] scanned {checked_count} tracked/staged paths, 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
