"""Verify strict double-blind anonymity across all tracked source and documentation files."""
from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".txt"}

FORBIDDEN_PATTERNS = [
    r"\bhanfeng\b",
    r"\bzhai\b",
    r"\bwei\s+cai\b",
    r"\bstanford\b",
    r"\bshell\b",
    r"\bhzhai\b",
    r"/home/",
    r"/users/",
    r"\bmc2\b",
    r"\bmc3\b",
    r"gpu-ampere",
    r"gpu-tesla",
    r"../../../machine_learning",
    r"/path/to/digital_rock",
    r"conda\s+activate\s+DRP",
    r"conda\s+activate\s+fft_solver",
    r"drive\.google\.com",
    r"co-authored-by",
    r"\bantigravity\b",
]


def test_no_identifying_or_cluster_leaks() -> None:
    compiled = [re.compile(pat, re.IGNORECASE) for pat in FORBIDDEN_PATTERNS]
    violations = []

    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.name == "test_anonymity.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for regex in compiled:
            if regex.search(text):
                violations.append((str(path.relative_to(REPO_ROOT)), regex.pattern))

    assert not violations, f"Double-blind anonymity violations found: {violations}"
