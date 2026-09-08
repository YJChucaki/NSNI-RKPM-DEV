"""Create a compact CSV summary for src-only punch results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = (
    "method", "full_level", "grid_nx_ny_nz", "nodes", "dofs",
    "pressure_mpa", "top_center_uz_mm", "compression_percent",
    "minimum_integration_jacobian", "maximum_integration_jacobian",
    "accepted_load_steps", "rejected_load_steps", "result_folder",
)


def summarize(root: Path, output: Path) -> Path:
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("framework") != "src-only":
            continue
        row = {field: data.get(field) for field in FIELDS}
        row["result_folder"] = str(path.parent.resolve())
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no src-only summary files below {root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    case_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=case_root / "result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.result_root / "summary.csv"
    print(summarize(args.result_root, output))


if __name__ == "__main__":
    main()
