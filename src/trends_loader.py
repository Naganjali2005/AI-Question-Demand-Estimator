"""Dynamic Google Trends CSV parser and relative interest feature extractor.

Handles:
- Arbitrary metadata rows before the true header (e.g., 'Category: All categories')
- Blank lines between metadata and CSV data
- Country/region suffixes in column names (e.g., 'keyword: (India)')
- Zero values, missing entries, and '<1' strings (preserved with flag)
- Date columns named Day, Week, Month, or Time
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    TRENDS_LT_ONE_VALUE,
    TRENDS_RECENT_WINDOW_FRACTION,
    TRENDS_SUBWEIGHT_MEAN,
    TRENDS_SUBWEIGHT_NONZERO,
    TRENDS_SUBWEIGHT_RECENT,
)
from src.utils import clean_whitespace

DATE_COLUMN_CANDIDATES = {"day", "week", "month", "date", "time"}
COUNTRY_SUFFIX_PATTERN = re.compile(r"\s*:\s*\(([^)]+)\)\s*$")
LT_ONE_PATTERN = re.compile(r"^\s*<\s*1(?:\.0+)?\s*$")


@dataclass
class TrendsLoadResult:
    """Container holding parsed Google Trends time series and summary stats."""

    timeseries_df: pd.DataFrame
    summary_df: pd.DataFrame
    metadata_lines: list[str] = field(default_factory=list)
    detected_region: str = "Unknown"
    date_column: str = "date"
    raw_to_clean_columns: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _read_raw_text(source: Path | str | bytes | io.IOBase) -> str:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Google Trends CSV not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    elif hasattr(source, "read"):
        content = source.read()
        raw_bytes = content.encode("utf-8") if isinstance(content, str) else content
    else:
        raise TypeError(f"Unsupported Google Trends source type: {type(source)}")

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def _find_header_index(lines: list[str]) -> int:
    """Locate the first CSV row whose first column looks like a date/time header."""
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or "," not in stripped:
            continue
        first_cell = stripped.split(",", 1)[0].strip().strip('"').lower()
        if first_cell in DATE_COLUMN_CANDIDATES:
            return idx
    # Fallback: first row with >= 2 columns where col 0 is non-empty and line below looks date-like
    date_like = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?")
    for idx in range(len(lines) - 1):
        if "," not in lines[idx]:
            continue
        next_first = lines[idx + 1].strip().split(",", 1)[0].strip().strip('"')
        if date_like.match(next_first):
            return idx
    raise ValueError(
        "Could not detect a Google Trends CSV header row (expected a Day/Week/Month/Date column)."
    )


def _parse_trend_value(value: Any, lt_one_proxy: float = TRENDS_LT_ONE_VALUE) -> tuple[float, bool]:
    """Convert a single Google Trends cell to (float_value, was_lt_one)."""
    if pd.isna(value):
        return 0.0, False
    text = str(value).strip()
    if not text:
        return 0.0, False
    if LT_ONE_PATTERN.match(text):
        return float(lt_one_proxy), True
    # Strip stray symbols (e.g., '%')
    text_clean = text.replace(",", "").replace("%", "")
    try:
        numeric = float(text_clean)
        return float(np.clip(numeric, 0.0, 100.0)), False
    except ValueError:
        return 0.0, False


def _strip_country_suffix(col_name: str) -> tuple[str, str | None]:
    match = COUNTRY_SUFFIX_PATTERN.search(col_name)
    if match:
        region = clean_whitespace(match.group(1))
        clean_name = clean_whitespace(COUNTRY_SUFFIX_PATTERN.sub("", col_name))
        return clean_name, region
    return clean_whitespace(col_name), None


def load_google_trends_csv(
    source: Path | str | bytes | io.IOBase,
    lt_one_proxy: float = TRENDS_LT_ONE_VALUE,
    recent_fraction: float = TRENDS_RECENT_WINDOW_FRACTION,
) -> TrendsLoadResult:
    """Parse a Google Trends CSV dynamically and compute keyword-level summary metrics."""
    raw_text = _read_raw_text(source)
    lines = raw_text.splitlines()
    if not lines:
        raise ValueError("Google Trends CSV is empty.")

    header_idx = _find_header_index(lines)
    metadata_lines = [ln.strip() for ln in lines[:header_idx] if ln.strip()]
    data_text = "\n".join(lines[header_idx:])

    raw_df = pd.read_csv(io.StringIO(data_text))
    if raw_df.empty or len(raw_df.columns) < 2:
        raise ValueError("Google Trends CSV contains no keyword data columns.")

    raw_date_col = raw_df.columns[0]
    ts_df = pd.DataFrame()
    ts_df["date"] = pd.to_datetime(raw_df[raw_date_col], errors="coerce")

    warnings: list[str] = []
    invalid_dates = int(ts_df["date"].isna().sum())
    if invalid_dates > 0:
        warnings.append(f"Dropped {invalid_dates} row(s) with unparseable dates.")

    raw_to_clean: dict[str, str] = {}
    regions: list[str] = []
    lt_one_counts: dict[str, int] = {}

    for col in raw_df.columns[1:]:
        clean_col, region = _strip_country_suffix(str(col))
        if not clean_col:
            continue
        # Ensure uniqueness if two raw columns normalize to the same label
        unique_col = clean_col
        counter = 2
        while unique_col in ts_df.columns:
            unique_col = f"{clean_col} ({counter})"
            counter += 1
        raw_to_clean[str(col)] = unique_col
        if region:
            regions.append(region)

        parsed_pairs = [_parse_trend_value(v, lt_one_proxy) for v in raw_df[col]]
        ts_df[unique_col] = [p[0] for p in parsed_pairs]
        lt_one_counts[unique_col] = sum(1 for p in parsed_pairs if p[1])

    ts_df = ts_df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if ts_df.empty:
        raise ValueError("Google Trends CSV has no valid date rows after parsing.")

    detected_region = regions[0] if regions else "Unknown"
    if len(set(regions)) > 1:
        detected_region = ", ".join(sorted(set(regions)))
        warnings.append(f"Multiple regions detected in column suffixes: {detected_region}")

    keyword_cols = [c for c in ts_df.columns if c != "date"]
    n_obs = len(ts_df)
    recent_n = max(1, int(np.ceil(n_obs * recent_fraction)))

    summary_rows: list[dict[str, Any]] = []
    for kw in keyword_cols:
        series = ts_df[kw].astype(float)
        mean_val = float(series.mean())
        median_val = float(series.median())
        max_val = float(series.max())
        nonzero_days = int((series > 0).sum())
        nonzero_pct = (nonzero_days / n_obs) * 100.0 if n_obs else 0.0
        recent_mean = float(series.tail(recent_n).mean())
        nonzero_mean = float(series[series > 0].mean()) if nonzero_days > 0 else 0.0
        momentum_ratio = (recent_mean / mean_val) if mean_val > 0 else (1.0 if recent_mean == 0 else 2.0)

        # Raw composite index (0-100) using transparent weights
        raw_composite = (
            TRENDS_SUBWEIGHT_MEAN * mean_val
            + TRENDS_SUBWEIGHT_RECENT * recent_mean
            + TRENDS_SUBWEIGHT_NONZERO * nonzero_pct
        )

        summary_rows.append(
            {
                "keyword": kw,
                "region": detected_region,
                "observations": n_obs,
                "date_start": ts_df["date"].min().strftime("%Y-%m-%d"),
                "date_end": ts_df["date"].max().strftime("%Y-%m-%d"),
                "mean_interest": round(mean_val, 2),
                "median_interest": round(median_val, 2),
                "max_interest": round(max_val, 2),
                "nonzero_mean_interest": round(nonzero_mean, 2),
                "nonzero_days": nonzero_days,
                "nonzero_days_pct": round(nonzero_pct, 2),
                "recent_window_days": recent_n,
                "recent_mean_interest": round(recent_mean, 2),
                "momentum_ratio": round(momentum_ratio, 2),
                "lt_one_count": lt_one_counts.get(kw, 0),
                "raw_composite_score": round(float(np.clip(raw_composite, 0.0, 100.0)), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        max_comp = float(summary_df["raw_composite_score"].max())
        if max_comp > 0:
            summary_df["relative_trends_score"] = (
                (summary_df["raw_composite_score"] / max_comp) * 100.0
            ).round(2)
        else:
            summary_df["relative_trends_score"] = 0.0
        summary_df = summary_df.sort_values("raw_composite_score", ascending=False).reset_index(drop=True)

    return TrendsLoadResult(
        timeseries_df=ts_df,
        summary_df=summary_df,
        metadata_lines=metadata_lines,
        detected_region=detected_region,
        date_column=str(raw_date_col),
        raw_to_clean_columns=raw_to_clean,
        warnings=warnings,
    )
