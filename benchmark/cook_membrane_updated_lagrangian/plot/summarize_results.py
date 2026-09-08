"""Collect Cook ``summary.json`` files into one CSV table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CASE_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=CASE_ROOT/"result")
    parser.add_argument("--output", type=Path,
                        default=CASE_ROOT/"plot"/"convergence.csv")
    args = parser.parse_args()
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in args.result_root.glob("*/summary.json")]
    if not rows:
        raise ValueError(f"no summary.json files found below {args.result_root}")
    rows.sort(key=lambda row: (row["method"], row["grid_nx_ny"]))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
