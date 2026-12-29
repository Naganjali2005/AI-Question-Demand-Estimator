"""Shared utility helpers for safe IO, hashing, and text normalization."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

# Matches currency expressions like ₹20,000, Rs. 20k, INR 15000, $500, €1,200.50
CURRENCY_PATTERN = re.compile(
    r"(?P<symbol>₹|rs\.?|inr|\$|€|£)\s*(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<suffix>[kKmMlL]|lakh|lakhs|cr|crore|crores)?\b",
    re.IGNORECASE,
)


def ensure_parent_dir(path: Path | str) -> Path:
    """Create parent directory if needed and return a Path object."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def safe_write_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """Atomically write a DataFrame to CSV using UTF-8 encoding."""
    target = ensure_parent_dir(path)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    tmp_path.replace(target)
    return target


def safe_read_csv(path: Path | str) -> pd.DataFrame:
    """Read a CSV with UTF-8/UTF-8-SIG/Latin-1 fallback."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"CSV file not found: {target}")
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(target, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(target, encoding="latin-1", errors="replace")


def safe_write_json(data: Any, path: Path | str) -> Path:
    """Write JSON data cleanly with UTF-8 encoding."""
    target = ensure_parent_dir(path)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
    tmp_path.replace(target)
    return target


def safe_read_json(path: Path | str, default: Any = None) -> Any:
    """Read JSON if it exists; otherwise return default."""
    target = Path(path)
    if not target.exists():
        return default
    with open(target, "r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_currency_tokens(text: str) -> str:
    """Normalize currency expressions into plain numbers while preserving meaning.

    Examples (domain-agnostic):
        'under ₹20,000' -> 'under 20000'
        'below Rs. 50k' -> 'below 50000'
        'around $1,200' -> 'around 1200'
        'under ₹1.5 lakh' -> 'under 150000'
    """

    def _replace(match: re.Match[str]) -> str:
        raw_amount = match.group("amount").replace(",", "")
        try:
            value = float(raw_amount)
        except ValueError:
            return match.group(0)
        suffix = (match.group("suffix") or "").lower()
        multiplier = 1.0
        if suffix == "k":
            multiplier = 1_000.0
        elif suffix in ("l", "lakh", "lakhs"):
            multiplier = 100_000.0
        elif suffix == "m":
            multiplier = 1_000_000.0
        elif suffix in ("cr", "crore", "crores"):
            multiplier = 10_000_000.0
        numeric = value * multiplier
        if numeric.is_integer():
            return str(int(numeric))
        return f"{numeric:.2f}"

    return CURRENCY_PATTERN.sub(_replace, text)


def clean_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip edges."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def stable_text_hash(texts: Iterable[str]) -> str:
    """Compute a deterministic short SHA-256 hash over a sequence of strings."""
    h = hashlib.sha256()
    for t in texts:
        h.update(str(t).encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def classify_by_thresholds(value: float, thresholds: list[tuple[float, str]]) -> str:
    """Return the first label whose lower bound is <= value."""
    for lower_bound, label in thresholds:
        if value >= lower_bound:
            return label
    return thresholds[-1][1] if thresholds else "Unknown"
