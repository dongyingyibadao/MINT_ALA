"""Build the verb-swap augmentation lookup table.

Usage
-----
# From workspace root:
python -m SDAT.text_augment.build_table \
    --tasks_parquet /path/to/libero/meta/tasks.parquet \
    --output SDAT/text_augment/augment_table.json \
    --max_neg_per_level 1

Or pass a plain text file (one task per line):
    --tasks_txt /path/to/tasks.txt

The output JSON has the form:
    {
        "put the bowl on the plate": {
            "hard_neg": [
                {"text": "open the bowl on the plate", "level": 3, "type": "verb_swap"},
                {"text": "push the bowl on the plate", "level": 2, "type": "verb_swap"}
            ],
            "soft_pos": []
        },
        ...
    }
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .verb_swap import augment


def _load_tasks(args: argparse.Namespace) -> list[str]:
    if args.tasks_parquet:
        try:
            import pandas as pd
        except ImportError:
            sys.exit("pandas is required to read .parquet files: pip install pandas pyarrow")
        df = pd.read_parquet(args.tasks_parquet)
        # LIBERO stores task text as the index
        return list(df.index)
    elif args.tasks_txt:
        lines = Path(args.tasks_txt).read_text().splitlines()
        return [l.strip() for l in lines if l.strip()]
    else:
        sys.exit("Provide either --tasks_parquet or --tasks_txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build text augmentation table")
    parser.add_argument("--tasks_parquet", type=str, default=None,
                        help="Path to LIBERO meta/tasks.parquet")
    parser.add_argument("--tasks_txt", type=str, default=None,
                        help="Plain-text file with one task per line")
    parser.add_argument("--output", type=str,
                        default="SDAT/text_augment/augment_table.json",
                        help="Output JSON path")
    parser.add_argument("--max_neg_per_level", type=int, default=1,
                        help="Max hard-negatives per difficulty level")
    args = parser.parse_args()

    tasks = _load_tasks(args)
    print(f"[build_table] Loaded {len(tasks)} tasks")

    table: dict = {}
    unmatched: list[str] = []

    for task in tasks:
        result = augment(task, max_neg_per_level=args.max_neg_per_level)
        table[task] = result
        if not result["hard_neg"]:
            unmatched.append(task)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)

    print(f"[build_table] Written to {out_path}")
    print(f"[build_table] Tasks with hard_neg:  {len(tasks) - len(unmatched)}/{len(tasks)}")
    if unmatched:
        print("[build_table] No hard-neg generated for:")
        for t in unmatched:
            print(f"    {t!r}")


if __name__ == "__main__":
    main()
