"""Ahrefs Free Keyword Generator CSV loader and explicit ordinal scoring module.

Important methodological rules:
1. Original thresholds (e.g., '>10000', '<100') are ALWAYS preserved verbatim.
2. Thresholds are mapped to a documented ordinal tier (0-6), normalized to 0-100,
   and are NEVER treated as exact monthly search counts.
3. Related keywords are NEVER blindly summed; instead, primary keywords anchor
   each question/cluster and related keywords provide bounded, non-additive breadth stats.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import AHREFS_MAX_ORDINAL_TIER, AHREFS_RELATED_BREADTH_MAX_BONUS
from src.utils import clean_whitespace

EXPECTED_COLUMNS = [
    "question_id",
    "keyword",
    "volume_raw",
    "volume_operator",
    "volume_threshold",
    "is_primary",
    "country",
    "source",
    "collected_date",
]

# Ordinal scale reference documentation (exposed in UI and README)
ORDINAL_SCALE_TABLE = [
    {"tier": 0.0, "score_0_100": 0.0, "condition": "Missing / 0 / unknown", "band_label": "No Data"},
    {"tier": 0.5, "score_0_100": 8.3, "condition": "< 10 (or <= 10)", "band_label": "Minimal (<10)"},
    {"tier": 1.0, "score_0_100": 16.7, "condition": "< 100 (or <= 100)", "band_label": "Low (<100)"},
    {"tier": 2.0, "score_0_100": 33.3, "condition": "> 100 (100 to <1,000)", "band_label": "Moderate-Low (>100)"},
    {"tier": 3.0, "score_0_100": 50.0, "condition": "> 1,000 (1,000 to <10,000)", "band_label": "Moderate (>1,000)"},
    {"tier": 4.0, "score_0_100": 66.7, "condition": "> 10,000 (10,000 to <100,000)", "band_label": "High (>10,000)"},
    {"tier": 5.0, "score_0_100": 83.3, "condition": "> 100,000 (100,000 to <1,000,000)", "band_label": "Very High (>100,000)"},
    {"tier": 6.0, "score_0_100": 100.0, "condition": ">= 1,000,000", "band_label": "Massive (>1,000,000)"},
]

VOLUME_RAW_PATTERN = re.compile(
    r"^\s*(?P<op><=|>=|<|>|=|~)?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<suffix>[kKmMbB])?\s*$"
)


@dataclass
class AhrefsLoadResult:
    """Container for scored Ahrefs primary and related keyword tables."""

    keywords_df: pd.DataFrame
    primary_summary_df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _read_df(source: Path | str | bytes | io.IOBase) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Ahrefs CSV not found: {p}")
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return pd.read_csv(p, encoding=encoding)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(p, encoding="latin-1", errors="replace")
    if isinstance(source, bytes):
        return pd.read_csv(io.BytesIO(source))
    return pd.read_csv(source)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in ("true", "1", "yes", "y", "primary")


def parse_volume_threshold(
    volume_raw: Any,
    volume_operator: Any = None,
    volume_threshold: Any = None,
) -> tuple[str, float | None]:
    """Normalize (operator, numeric_threshold) from explicit columns or volume_raw text."""
    op = "" if pd.isna(volume_operator) else str(volume_operator).strip()
    thresh: float | None = None

    if not pd.isna(volume_threshold):
        try:
            thresh = float(str(volume_threshold).replace(",", "").strip())
        except ValueError:
            thresh = None

    # Normalize word operators if present (e.g., "greater than", "less than")
    op_lower = op.lower()
    if op_lower in ("gt", "greater than", "more than", "above", "over"):
        op = ">"
    elif op_lower in ("gte", "at least", ">="):
        op = ">="
    elif op_lower in ("lt", "less than", "below", "under"):
        op = "<"
    elif op_lower in ("lte", "at most", "<="):
        op = "<="
    elif op_lower in ("eq", "equal", "exact", "="):
        op = "="

    if thresh is None or (not op and not pd.isna(volume_raw)):
        raw_str = "" if pd.isna(volume_raw) else str(volume_raw).strip()
        # Handle textual phrases like "greater than 10000" or "less than 100"
        raw_str = re.sub(r"\bgreater\s+than\b|\bmore\s+than\b|\babove\b", ">", raw_str, flags=re.I)
        raw_str = re.sub(r"\bless\s+than\b|\bbelow\b|\bunder\b", "<", raw_str, flags=re.I)
        match = VOLUME_RAW_PATTERN.match(raw_str)
        if match:
            parsed_op = match.group("op") or op or "="
            num = float(match.group("num").replace(",", ""))
            suffix = (match.group("suffix") or "").lower()
            mult = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}.get(suffix, 1.0)
            op = parsed_op
            thresh = num * mult

    return op, thresh


def compute_ordinal_score(
    operator: str,
    threshold: float | None,
    max_tier: float = AHREFS_MAX_ORDINAL_TIER,
) -> tuple[float, float, str, bool]:
    """Map a volume threshold and operator to (ordinal_tier, score_0_100, band_label, is_exact).

    Purely log10-bucket ordinal rule so arbitrary thresholds (>500, >5000, <100, >100000)
    work dynamically without hardcoding specific values.
    """
    if threshold is None or threshold <= 0:
        return 0.0, 0.0, "No Data", False

    if operator in ("<", "<="):
        if threshold <= 10:
            tier = 0.5
            label = f"Minimal (<={int(threshold)})"
        elif threshold <= 100:
            tier = 1.0
            label = f"Low (<{int(threshold):,})"
        else:
            # Place strictly below the corresponding lower-bound tier
            tier = max(1.0, math.floor(math.log10(threshold)) - 0.5)
            label = f"Upper-bounded (<{int(threshold):,})"
        score = float(np.clip((tier / max_tier) * 100.0, 0.0, 100.0))
        return round(tier, 2), round(score, 2), label, False

    if operator in (">", ">=", "~"):
        # log10(100)=2 -> tier 2; log10(1000)=3 -> tier 3; log10(10000)=4 -> tier 4
        if threshold < 10:
            tier = 0.5
        elif threshold < 100:
            tier = 1.5
        else:
            tier = min(max_tier, float(math.floor(math.log10(threshold))))
        # Add subtle intra-decade ordinal offset for thresholds like >500 or >5000
        if threshold >= 100:
            decade = 10 ** math.floor(math.log10(threshold))
            ratio = threshold / decade
            if ratio > 1.0:
                tier = min(max_tier, tier + min(0.6, math.log10(ratio) * 0.6))
        label_map = {
            0.5: "Minimal",
            1.0: "Low",
            1.5: "Low",
            2.0: "Moderate-Low",
            3.0: "Moderate",
            4.0: "High",
            5.0: "Very High",
            6.0: "Massive",
        }
        band_name = label_map.get(math.floor(tier) if tier >= 2 else tier, "Moderate")
        label = f"{band_name} ({operator}{int(threshold):,})"
        score = float(np.clip((tier / max_tier) * 100.0, 0.0, 100.0))
        return round(tier, 2), round(score, 2), label, False

    # Exact / '=' value: place continuously within log10 ordinal scale
    if threshold < 10:
        tier = 0.5
    else:
        tier = min(max_tier, max(1.0, math.log10(threshold)))
    score = float(np.clip((tier / max_tier) * 100.0, 0.0, 100.0))
    return round(tier, 2), round(score, 2), f"Exact (~{int(threshold):,})", True


def _standardize_dataframe(df: pd.DataFrame, is_primary_file: bool = False) -> pd.DataFrame:
    df = df.copy()
    df.columns = [clean_whitespace(str(c)).lower().replace(" ", "_") for c in df.columns]

    if "keyword" not in df.columns:
        raise ValueError(f"Ahrefs CSV is missing required 'keyword' column. Found: {list(df.columns)}")

    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            if col == "is_primary":
                df[col] = is_primary_file
            elif col == "source":
                df[col] = "ahrefs_keyword_generator"
            else:
                df[col] = None

    df["keyword"] = df["keyword"].astype(str).map(clean_whitespace)
    df["is_primary"] = df["is_primary"].map(_parse_bool) if not is_primary_file else True

    # Deduplicate exact (question_id, normalized keyword) entries to prevent double-counting
    df["_kw_norm"] = df["keyword"].str.lower()
    df = df.drop_duplicates(subset=["question_id", "_kw_norm"], keep="first").drop(columns=["_kw_norm"])

    parsed = [
        parse_volume_threshold(row["volume_raw"], row["volume_operator"], row["volume_threshold"])
        for _, row in df.iterrows()
    ]
    df["parsed_operator"] = [p[0] for p in parsed]
    df["parsed_threshold"] = [p[1] for p in parsed]

    scored = [
        compute_ordinal_score(op, thresh)
        for op, thresh in zip(df["parsed_operator"], df["parsed_threshold"])
    ]
    df["ordinal_tier"] = [s[0] for s in scored]
    df["ordinal_score_0_100"] = [s[1] for s in scored]
    df["ordinal_band"] = [s[2] for s in scored]
    df["is_exact_volume"] = [s[3] for s in scored]

    return df.reset_index(drop=True)


def load_ahrefs_data(
    keywords_source: Path | str | bytes | io.IOBase | None = None,
    primary_source: Path | str | bytes | io.IOBase | None = None,
    include_breadth_bonus: bool = True,
    max_breadth_bonus: float = AHREFS_RELATED_BREADTH_MAX_BONUS,
) -> AhrefsLoadResult:
    """Load and score Ahrefs CSV file(s) without blindly summing related keywords."""
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []

    if keywords_source is not None:
        kw_df = _standardize_dataframe(_read_df(keywords_source), is_primary_file=False)
        frames.append(kw_df)

    if primary_source is not None:
        prim_df = _standardize_dataframe(_read_df(primary_source), is_primary_file=True)
        frames.append(prim_df)

    if not frames:
        raise ValueError("At least one Ahrefs CSV source must be provided.")

    if len(frames) == 2:
        combined = pd.concat(frames, ignore_index=True)
        # Prefer primary flag when same (question_id, keyword) appears in both files
        combined["_kw_norm"] = combined["keyword"].str.lower()
        combined = combined.sort_values("is_primary", ascending=False)
        before_n = len(combined)
        combined = combined.drop_duplicates(subset=["question_id", "_kw_norm"], keep="first")
        deduped = before_n - len(combined)
        if deduped > 0:
            warnings.append(f"Deduplicated {deduped} overlapping row(s) across Ahrefs CSV files.")
        combined = combined.drop(columns=["_kw_norm"]).reset_index(drop=True)
    else:
        combined = frames[0]

    # Build primary-anchored summary (one row per question_id or primary keyword group)
    has_qid = combined["question_id"].notna() & (combined["question_id"].astype(str).str.strip() != "")
    if has_qid.any():
        group_col = "question_id"
    else:
        warnings.append("No 'question_id' values found; grouping each keyword independently.")
        combined = combined.copy()
        combined["question_id"] = [f"KW{i+1}" for i in range(len(combined))]
        group_col = "question_id"

    summary_rows: list[dict[str, Any]] = []
    for qid, grp in combined.groupby(group_col, dropna=False, sort=False):
        primary_rows = grp[grp["is_primary"]]
        related_rows = grp[~grp["is_primary"]]

        if not primary_rows.empty:
            anchor = primary_rows.sort_values("ordinal_tier", ascending=False).iloc[0]
        else:
            anchor = grp.sort_values("ordinal_tier", ascending=False).iloc[0]
            warnings.append(f"No explicit primary keyword for '{qid}'; anchored on highest-tier row '{anchor['keyword']}'.")

        related_count = len(related_rows)
        max_rel_tier = float(related_rows["ordinal_tier"].max()) if related_count > 0 else 0.0
        median_rel_tier = float(related_rows["ordinal_tier"].median()) if related_count > 0 else 0.0
        rel_above_t2 = int((related_rows["ordinal_tier"] >= 2.0).sum()) if related_count > 0 else 0

        # Bounded, non-additive breadth adjustment: rewards semantic cluster richness
        # WITHOUT summing overlapping keyword search volumes.
        breadth_bonus = 0.0
        if include_breadth_bonus and related_count > 0:
            # log1p(related_count) / log1p(20) saturates smoothly near 20 related terms
            breadth_factor = min(1.0, math.log1p(related_count) / math.log1p(20))
            quality_factor = min(1.0, max(0.25, max_rel_tier / AHREFS_MAX_ORDINAL_TIER))
            breadth_bonus = round(max_breadth_bonus * breadth_factor * quality_factor, 2)

        anchor_score = float(anchor["ordinal_score_0_100"])
        composite_ahrefs_score = round(min(100.0, anchor_score + breadth_bonus), 2)

        summary_rows.append(
            {
                "question_id": qid,
                "primary_keyword": anchor["keyword"],
                "volume_raw": anchor["volume_raw"],
                "volume_operator": anchor["parsed_operator"],
                "volume_threshold": anchor["parsed_threshold"],
                "ordinal_tier": float(anchor["ordinal_tier"]),
                "ordinal_band": anchor["ordinal_band"],
                "primary_ordinal_score": anchor_score,
                "related_keyword_count": related_count,
                "max_related_tier": round(max_rel_tier, 2),
                "median_related_tier": round(median_rel_tier, 2),
                "related_above_tier2_count": rel_above_t2,
                "breadth_bonus": breadth_bonus,
                "composite_ahrefs_score": composite_ahrefs_score,
                "country": anchor.get("country", None),
                "source": anchor.get("source", "ahrefs_keyword_generator"),
                "collected_date": anchor.get("collected_date", None),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return AhrefsLoadResult(
        keywords_df=combined,
        primary_summary_df=summary_df,
        warnings=warnings,
    )
