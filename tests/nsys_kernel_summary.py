# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Aggregate CUDA kernel timings from Nsight Systems sqlite exports."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path


def _kernel_rows(db_path: Path) -> list[dict[str, float | int | str]]:
    """Read per-kernel aggregate rows from one NSYS sqlite export.

    Args:
        db_path: Path to an NSYS sqlite export.

    Returns:
        Rows sorted by descending kernel total time.
    """

    con = sqlite3.connect(db_path)
    query = """
        SELECT s.value AS kernel_name,
               COUNT(*) AS count,
               SUM(k.end - k.start) / 1000000.0 AS total_ms,
               AVG(k.end - k.start) / 1000.0 AS avg_us,
               MIN(k.end - k.start) / 1000.0 AS min_us,
               MAX(k.end - k.start) / 1000.0 AS max_us
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        GROUP BY s.value
        ORDER BY total_ms DESC
    """
    data = list(con.execute(query))
    total_ms = sum(row[2] for row in data)
    rows: list[dict[str, float | int | str]] = []
    for kernel_name, count, kernel_total_ms, avg_us, min_us, max_us in data:
        rows.append(
            {
                "profile": db_path.stem,
                "kernel_name": kernel_name,
                "count": count,
                "total_ms": kernel_total_ms,
                "avg_us": avg_us,
                "min_us": min_us,
                "max_us": max_us,
                "pct_of_profile_kernel_time": (
                    100.0 * kernel_total_ms / total_ms if total_ms else 0.0
                ),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    """Write dictionaries to CSV.

    Args:
        path: Output CSV path.
        rows: Non-empty list of rows.
    """

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--top", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    """Aggregate all sqlite exports in one directory and print top kernels."""

    args = parse_args()
    sqlite_paths = sorted(args.directory.glob("*.sqlite"))
    if not sqlite_paths:
        raise FileNotFoundError(f"no .sqlite files under {args.directory}")

    all_rows: list[dict[str, float | int | str]] = []
    profile_rows: list[dict[str, float | int | str]] = []
    for db_path in sqlite_paths:
        rows = _kernel_rows(db_path)
        total_ms = sum(float(row["total_ms"]) for row in rows)
        profile_rows.append(
            {
                "profile": db_path.stem,
                "kernel_kinds": len(rows),
                "kernel_launches": sum(int(row["count"]) for row in rows),
                "kernel_total_ms": total_ms,
            }
        )
        all_rows.extend(rows)

    _write_csv(args.directory / "kernel_summary_all.csv", all_rows)
    _write_csv(args.directory / "kernel_summary_profiles.csv", profile_rows)

    print("PROFILE SUMMARY")
    for row in profile_rows:
        print(row)
    print("\nTOP KERNELS")
    for profile in [str(row["profile"]) for row in profile_rows]:
        print(f"\n## {profile}")
        rows = [row for row in all_rows if row["profile"] == profile]
        for row in rows[: args.top]:
            name = str(row["kernel_name"])
            if len(name) > 150:
                name = name[:147] + "..."
            print(
                f"{int(row['count']):3d} "
                f"total_ms={float(row['total_ms']):.3f} "
                f"avg_us={float(row['avg_us']):.3f} "
                f"pct={float(row['pct_of_profile_kernel_time']):.1f}% "
                f"{name}"
            )


if __name__ == "__main__":
    main()
