"""Streaming ingestion pipeline for allenai/WildChat-1M via Hugging Face Datasets.

Design guarantees:
- Streams records incrementally; NEVER downloads the full 3.36 GB dataset.
- Supports schema and country-value inspection prior to filtering.
- Extracts ONLY user messages ('role' == 'user') for Indian conversations.
- Retains required fields: conversation_id, prompt, country, language, timestamp, model, source.
- Configurable scan size (default 10,000; supports scaling to 50,000+).
- Handles network failures, missing/renamed fields, and empty results gracefully.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from config import (
    DEFAULT_WILDCHAT_META_PATH,
    DEFAULT_WILDCHAT_PATH,
    WILDCHAT_DATASET_NAME,
    WILDCHAT_DEFAULT_SAMPLE_SIZE,
    WILDCHAT_REQUIRED_FIELDS,
    WILDCHAT_TARGET_COUNTRY,
)
from src.utils import clean_whitespace, safe_write_csv, safe_write_json

# Candidate field names in case upstream schema evolves
CONVERSATION_ID_KEYS = ("conversation_id", "conversation_hash", "id", "hash")
COUNTRY_KEYS = ("country", "user_country", "location_country")
LANGUAGE_KEYS = ("language", "lang")
TIMESTAMP_KEYS = ("timestamp", "created_at", "date", "time")
MODEL_KEYS = ("model", "model_name")
CONVERSATION_TURNS_KEYS = ("conversation", "messages", "turns")


@dataclass
class WildChatInspectionReport:
    """Schema and country distribution preview from streaming a small sample."""

    dataset_name: str
    inspected_rows: int
    available_fields: list[str]
    field_types: dict[str, str]
    sample_turn_keys: list[str]
    top_countries: list[tuple[str, int]]
    top_languages: list[tuple[str, int]]
    india_matches_in_sample: int
    detected_country_field: str | None
    detected_id_field: str | None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "inspected_rows": self.inspected_rows,
            "available_fields": self.available_fields,
            "field_types": self.field_types,
            "sample_turn_keys": self.sample_turn_keys,
            "top_countries": self.top_countries,
            "top_languages": self.top_languages,
            "india_matches_in_sample": self.india_matches_in_sample,
            "detected_country_field": self.detected_country_field,
            "detected_id_field": self.detected_id_field,
            "warnings": self.warnings,
            "error": self.error,
        }


@dataclass
class WildChatStreamResult:
    """Outcome summary returned after streaming and saving WildChat India prompts."""

    prompts_df: pd.DataFrame
    meta: dict[str, Any]
    saved_csv_path: Path | None = None
    saved_meta_path: Path | None = None
    error: str | None = None


def _pick_first_present_key(row: dict[str, Any], candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        if key in row:
            return key
    return None


def _is_target_country(value: Any, target_country: str = WILDCHAT_TARGET_COUNTRY) -> bool:
    if value is None:
        return False
    norm = str(value).strip().lower()
    if not norm:
        return False
    target = target_country.strip().lower()
    if target == "india":
        return norm in ("india", "in", "republic of india") or "india" in norm
    return norm == target or target in norm


def _make_conversation_id(row: dict[str, Any], id_key: str | None, row_idx: int) -> str:
    if id_key and row.get(id_key) is not None and str(row.get(id_key)).strip():
        return str(row[id_key]).strip()
    fallback_seed = f"{row.get('timestamp', '')}|{row.get('model', '')}|{row_idx}"
    return f"wc_{hashlib.sha1(fallback_seed.encode('utf-8')).hexdigest()[:12]}"


def _extract_user_prompts(row: dict[str, Any]) -> list[str]:
    turns_key = _pick_first_present_key(row, CONVERSATION_TURNS_KEYS)
    if not turns_key:
        return []
    turns = row.get(turns_key)
    if not isinstance(turns, list):
        return []
    prompts: list[str] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", "")).strip().lower()
        if role != "user":
            continue
        content = clean_whitespace(turn.get("content", ""))
        if content:
            prompts.append(content)
    return prompts


def inspect_wildchat_schema(
    sample_size: int = 200,
    dataset_name: str = WILDCHAT_DATASET_NAME,
    target_country: str = WILDCHAT_TARGET_COUNTRY,
) -> WildChatInspectionReport:
    """Stream a small sample of WildChat-1M to inspect actual fields and country values."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return WildChatInspectionReport(
            dataset_name=dataset_name,
            inspected_rows=0,
            available_fields=[],
            field_types={},
            sample_turn_keys=[],
            top_countries=[],
            top_languages=[],
            india_matches_in_sample=0,
            detected_country_field=None,
            detected_id_field=None,
            error="The 'datasets' package is not installed. Run: pip install datasets",
        )

    warnings: list[str] = []
    field_types: dict[str, str] = {}
    turn_keys: set[str] = set()
    countries: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    india_matches = 0
    country_key: str | None = None
    id_key: str | None = None
    inspected = 0

    try:
        stream = load_dataset(dataset_name, split="train", streaming=True)
        for row in stream:
            if inspected == 0:
                field_types = {k: type(v).__name__ for k, v in row.items()}
                country_key = _pick_first_present_key(row, COUNTRY_KEYS)
                id_key = _pick_first_present_key(row, CONVERSATION_ID_KEYS)
                if not country_key:
                    warnings.append("No recognized country field found in dataset schema.")
            turns_key = _pick_first_present_key(row, CONVERSATION_TURNS_KEYS)
            if turns_key and isinstance(row.get(turns_key), list) and row[turns_key]:
                first_turn = row[turns_key][0]
                if isinstance(first_turn, dict):
                    turn_keys.update(first_turn.keys())

            if country_key:
                c_val = str(row.get(country_key) or "Missing").strip() or "Missing"
                countries[c_val] += 1
                if _is_target_country(c_val, target_country):
                    india_matches += 1

            lang_key = _pick_first_present_key(row, LANGUAGE_KEYS)
            if lang_key:
                l_val = str(row.get(lang_key) or "Missing").strip() or "Missing"
                languages[l_val] += 1

            inspected += 1
            if inspected >= sample_size:
                break
    except Exception as exc:
        return WildChatInspectionReport(
            dataset_name=dataset_name,
            inspected_rows=inspected,
            available_fields=list(field_types.keys()),
            field_types=field_types,
            sample_turn_keys=sorted(turn_keys),
            top_countries=countries.most_common(15),
            top_languages=languages.most_common(10),
            india_matches_in_sample=india_matches,
            detected_country_field=country_key,
            detected_id_field=id_key,
            warnings=warnings,
            error=f"Network or Hugging Face streaming error: {type(exc).__name__}: {exc}",
        )

    if inspected == 0:
        warnings.append("Stream returned zero rows.")

    return WildChatInspectionReport(
        dataset_name=dataset_name,
        inspected_rows=inspected,
        available_fields=list(field_types.keys()),
        field_types=field_types,
        sample_turn_keys=sorted(turn_keys),
        top_countries=countries.most_common(15),
        top_languages=languages.most_common(10),
        india_matches_in_sample=india_matches,
        detected_country_field=country_key,
        detected_id_field=id_key,
        warnings=warnings,
    )


def stream_wildchat_india(
    max_scan: int = WILDCHAT_DEFAULT_SAMPLE_SIZE,
    output_csv: Path | str = DEFAULT_WILDCHAT_PATH,
    output_meta: Path | str = DEFAULT_WILDCHAT_META_PATH,
    dataset_name: str = WILDCHAT_DATASET_NAME,
    target_country: str = WILDCHAT_TARGET_COUNTRY,
    progress_callback: Callable[[int, int, int, int], None] | None = None,
    use_tqdm: bool = True,
) -> WildChatStreamResult:
    """Stream up to `max_scan` WildChat-1M conversations and save Indian user prompts."""
    meta: dict[str, Any] = {
        "dataset_name": dataset_name,
        "target_country": target_country,
        "requested_max_scan": int(max_scan),
        "scanned_conversations": 0,
        "india_conversations": 0,
        "extracted_user_prompts": 0,
        "malformed_rows_skipped": 0,
        "observed_top_countries": [],
        "observed_languages_in_india": [],
        "detected_fields": {},
        "warnings": [],
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    empty_df = pd.DataFrame(columns=WILDCHAT_REQUIRED_FIELDS)

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        err = "The 'datasets' package is not installed. Run: pip install datasets"
        meta["warnings"].append(err)
        return WildChatStreamResult(prompts_df=empty_df, meta=meta, error=err)

    records: list[dict[str, Any]] = []
    country_counts: Counter[str] = Counter()
    india_langs: Counter[str] = Counter()
    pbar = None

    if use_tqdm:
        try:
            from tqdm import tqdm  # type: ignore

            pbar = tqdm(total=max_scan, desc="Streaming WildChat-1M", unit="conv")
        except ImportError:
            pbar = None

    try:
        stream = load_dataset(dataset_name, split="train", streaming=True)
        country_key: str | None = None
        id_key: str | None = None
        lang_key: str | None = None
        ts_key: str | None = None
        model_key: str | None = None

        for idx, row in enumerate(stream):
            if idx >= max_scan:
                break

            if not isinstance(row, dict):
                meta["malformed_rows_skipped"] += 1
                continue

            if idx == 0:
                country_key = _pick_first_present_key(row, COUNTRY_KEYS)
                id_key = _pick_first_present_key(row, CONVERSATION_ID_KEYS)
                lang_key = _pick_first_present_key(row, LANGUAGE_KEYS)
                ts_key = _pick_first_present_key(row, TIMESTAMP_KEYS)
                model_key = _pick_first_present_key(row, MODEL_KEYS)
                meta["detected_fields"] = {
                    "country": country_key,
                    "conversation_id": id_key,
                    "language": lang_key,
                    "timestamp": ts_key,
                    "model": model_key,
                }
                if not country_key:
                    meta["warnings"].append(
                        f"Country field not found among keys {list(row.keys())}; cannot filter by {target_country}."
                    )
                    break

            meta["scanned_conversations"] += 1
            c_val = row.get(country_key) if country_key else None
            country_label = str(c_val).strip() if c_val else "Missing"
            country_counts[country_label] += 1

            if _is_target_country(c_val, target_country):
                user_prompts = _extract_user_prompts(row)
                if user_prompts:
                    meta["india_conversations"] += 1
                    conv_id = _make_conversation_id(row, id_key, idx)
                    lang_val = str(row.get(lang_key) or "").strip() if lang_key else ""
                    ts_raw = row.get(ts_key) if ts_key else ""
                    ts_val = ts_raw.isoformat() if hasattr(ts_raw, "isoformat") else str(ts_raw or "")
                    model_val = str(row.get(model_key) or "").strip() if model_key else ""
                    if lang_val:
                        india_langs[lang_val] += 1

                    for prompt_text in user_prompts:
                        records.append(
                            {
                                "conversation_id": conv_id,
                                "prompt": prompt_text,
                                "country": country_label,
                                "language": lang_val,
                                "timestamp": ts_val,
                                "model": model_val,
                                "source": dataset_name,
                            }
                        )

            if pbar is not None:
                pbar.update(1)
                if (idx + 1) % 500 == 0:
                    pbar.set_postfix(
                        india_convs=meta["india_conversations"], prompts=len(records)
                    )

            if progress_callback is not None and ((idx + 1) % 250 == 0 or (idx + 1) == max_scan):
                progress_callback(
                    meta["scanned_conversations"],
                    max_scan,
                    meta["india_conversations"],
                    len(records),
                )
    except Exception as exc:
        err = f"Streaming interrupted ({type(exc).__name__}): {exc}"
        meta["warnings"].append(err)
        if not records:
            meta["observed_top_countries"] = country_counts.most_common(15)
            safe_write_json(meta, output_meta)
            return WildChatStreamResult(prompts_df=empty_df, meta=meta, saved_meta_path=Path(output_meta), error=err)
    finally:
        if pbar is not None:
            pbar.close()

    meta["extracted_user_prompts"] = len(records)
    meta["observed_top_countries"] = country_counts.most_common(15)
    meta["observed_languages_in_india"] = india_langs.most_common(10)

    df = pd.DataFrame(records, columns=WILDCHAT_REQUIRED_FIELDS) if records else empty_df
    if df.empty:
        meta["warnings"].append(
            f"No prompts matched country='{target_country}' within {meta['scanned_conversations']} scanned conversations. "
            "Try increasing the sample size (e.g., 50,000)."
        )

    csv_path = safe_write_csv(df, output_csv)
    meta_path = safe_write_json(meta, output_meta)
    return WildChatStreamResult(
        prompts_df=df,
        meta=meta,
        saved_csv_path=csv_path,
        saved_meta_path=meta_path,
    )


def load_local_wildchat_csv(csv_path: Path | str = DEFAULT_WILDCHAT_PATH) -> pd.DataFrame:
    """Load an already-extracted local WildChat India CSV and validate expected fields."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"WildChat CSV not found: {p}")
    df = pd.read_csv(p, encoding="utf-8-sig")
    if "prompt" not in df.columns:
        raise ValueError(f"WildChat CSV must contain a 'prompt' column. Found: {list(df.columns)}")
    for col in WILDCHAT_REQUIRED_FIELDS:
        if col not in df.columns:
            df[col] = ""
    df["prompt"] = df["prompt"].fillna("").astype(str).map(clean_whitespace)
    df = df[df["prompt"] != ""].reset_index(drop=True)
    return df
