"""CLI utility to inspect allenai/WildChat-1M schema and country values via streaming."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import WILDCHAT_DATASET_NAME, WILDCHAT_TARGET_COUNTRY
from src.wildchat_streamer import inspect_wildchat_schema


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect WildChat-1M schema and sample country distribution without downloading the full dataset."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=200,
        help="Number of streamed conversations to inspect (default: 200).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=WILDCHAT_DATASET_NAME,
        help=f"Hugging Face dataset ID (default: {WILDCHAT_DATASET_NAME}).",
    )
    parser.add_argument(
        "--country",
        type=str,
        default=WILDCHAT_TARGET_COUNTRY,
        help=f"Target country to check (default: {WILDCHAT_TARGET_COUNTRY}).",
    )
    args = parser.parse_args()

    print(f"Inspecting first {args.sample_size} streamed rows from {args.dataset}...")
    report = inspect_wildchat_schema(
        sample_size=args.sample_size,
        dataset_name=args.dataset,
        target_country=args.country,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 1 if report.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
