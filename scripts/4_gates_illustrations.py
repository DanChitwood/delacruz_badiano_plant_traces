#!/usr/bin/env python3
"""
Extract unique illustration IDs from the Nahuatl names CSV into a
numerically sorted lookup table for joining with Gates (1939) annotations.

Run from the project scripts directory:

    python 4_extract_gates_illustrations.py

Input:
    ../data/FOR NAHUATL REVIEW - Nahuatl names.csv

Output:
    ../outputs/gates_illustrations.csv
"""

from pathlib import Path
import csv
import re


# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_CSV = Path("../data/FOR NAHUATL REVIEW - Nahuatl names.csv")
OUTPUT_CSV = Path("../outputs/gates_illustrations.csv")


# ============================================================================
# HELPERS
# ============================================================================

def normalize_illustration_id(raw_token: str) -> str:
    token = raw_token.strip()
    match = re.fullmatch(r"p(\d+)[_-](\d+)", token, flags=re.IGNORECASE)
    if match:
        page = int(match.group(1))
        idx = int(match.group(2))
        return f"p{page:03d}_{idx:02d}"
    return token


def numeric_sort_key(illustration_id: str):
    match = re.fullmatch(r"p(\d+)[_-](\d+)", illustration_id, flags=re.IGNORECASE)
    if match:
        return (0, int(match.group(1)), int(match.group(2)), illustration_id.lower())
    nums = [int(n) for n in re.findall(r"\d+", illustration_id)]
    return (1, *nums, illustration_id.lower())


# ============================================================================
# MAIN
# ============================================================================

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV.resolve()}")

    rows_by_illustration = {}
    duplicate_conflicts = []
    total_rows_read = 0
    total_tokens_seen = 0

    with open(INPUT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"ID", "official_name", "illustrations"}
        missing = required_cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing required column(s) in {INPUT_CSV}: {sorted(missing)}"
            )

        for row in reader:
            total_rows_read += 1
            entry_id = (row.get("ID") or "").strip()
            official_name = (row.get("official_name") or "").strip()
            raw_illustrations = (row.get("illustrations") or "").strip()

            if not raw_illustrations:
                continue

            for part in raw_illustrations.split(";"):
                token = part.strip()
                if not token:
                    continue

                total_tokens_seen += 1
                ill_id = normalize_illustration_id(token)

                record = {
                    "illustration": ill_id,
                    "ID": entry_id,
                    "official_name": official_name,
                }

                if ill_id not in rows_by_illustration:
                    rows_by_illustration[ill_id] = record
                else:
                    existing = rows_by_illustration[ill_id]
                    if (existing["ID"], existing["official_name"]) != (
                        entry_id,
                        official_name,
                    ):
                        duplicate_conflicts.append((ill_id, existing, record))

    sorted_ids = sorted(rows_by_illustration.keys(), key=numeric_sort_key)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["illustration", "ID", "official_name"],
        )
        writer.writeheader()
        for ill_id in sorted_ids:
            writer.writerow(rows_by_illustration[ill_id])

    print(f"Rows read:               {total_rows_read}")
    print(f"Illustration tokens seen:{total_tokens_seen}")
    print(f"Unique illustrations:    {len(sorted_ids)}")
    print(f"Saved CSV:               {OUTPUT_CSV}")

    if duplicate_conflicts:
        print(
            f"\nWARNING: {len(duplicate_conflicts)} illustration ID(s) appeared "
            "with differing ID/official_name (kept first occurrence):"
        )
        for ill_id, first_rec, later_rec in duplicate_conflicts:
            print(
                f"  {ill_id}: kept ({first_rec['ID']}, {first_rec['official_name']}) "
                f"vs skipped ({later_rec['ID']}, {later_rec['official_name']})"
            )


if __name__ == "__main__":
    main()
