"""CLI script to stream WildChat-1M and save Indian user prompts locally."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DEFAULT_WILDCHAT_META_PATH,
    DEFAULT_WILDCHAT_PATH,
    WILDCHAT_DATASET_NAME,
    WILDCHAT_DEFAULT_SAMPLE_SIZE,
    WILDCHAT_TARGET_COUNTRY,
)
from src.wildchat_streamer import stream_wildchat_india


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream allenai/WildChat-1M and extract Indian user prompts into CSV."
    )
    parser.add_argument(
        "--max-scan",
        type=int,
        default=WILDCHAT_DEFAULT_SAMPLE_SIZE,
        help=f"Maximum conversations to scan (default: {WILDCHAT_DEFAULT_SAMPLE_SIZE}; e.g., 50000).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_WILDCHAT_PATH),
        help=f"Output CSV path (default: {DEFAULT_WILDCHAT_PATH}).",
    )
    parser.add_argument(
        "--meta-output",
        type=str,
        default=str(DEFAULT_WILDCHAT_META_PATH),
        help=f"Output metadata JSON path (default: {DEFAULT_WILDCHAT_META_PATH}).",
    )
    parser.add_argument(
        "--country",
        type=str,
        default=WILDCHAT_TARGET_COUNTRY,
        help=f"Target country filter (default: {WILDCHAT_TARGET_COUNTRY}).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=WILDCHAT_DATASET_NAME,
        help=f"Hugging Face dataset ID (default: {WILDCHAT_DATASET_NAME}).",
    )
    args = parser.parse_args()

    print(
        f"Streaming up to {args.max_scan:,} conversations from {args.dataset} "
        f"(country filter: '{args.country}')..."
    )
    result = stream_wildchat_india(
        max_scan=args.max_scan,
        output_csv=args.output,
        output_meta=args.meta_output,
        dataset_name=args.dataset,
        target_country=args.country,
        use_tqdm=True,
    )

    print("\n--- WildChat-1M Streaming Summary ---")
    print(json.dumps(result.meta, indent=2, ensure_ascii=False))
    if result.saved_csv_path:
        print(f"Saved prompts CSV: {result.saved_csv_path}")
    if result.saved_meta_path:
        print(f"Saved metadata JSON: {result.saved_meta_path}")
    if result.error:
        print(f"ERROR: {result.error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
