from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
POP_EXTRA_DIR = BASE_DIR / "pop_extra"


def find_pop_file(pattern: str) -> Path:
    matches = sorted(POP_EXTRA_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Population file matching '{pattern}' not found in {POP_EXTRA_DIR}")
    return matches[0]


def parse_dec_population(csv_path: Path, col_name: str) -> dict[str, dict[str, str | float]]:
    with csv_path.open(encoding="cp949", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    if col_name not in header:
        raise ValueError(f"Column '{col_name}' not found in {csv_path.name}")
    col_idx = header.index(col_name)

    out: dict[str, dict[str, str | float]] = {}
    for row in rows[1:]:
        if not row or len(row) <= col_idx:
            continue
        m = re.search(r"^(.*?)\s*\((\d{10})\)\s*$", row[0].strip())
        if not m:
            continue
        name, code = m.group(1).strip(), m.group(2)
        val_str = row[col_idx].replace(",", "").strip()
        if not val_str or val_str in {"-", "NA"}:
            continue
        out[code] = {"name": name, "code": code, "population": float(val_str)}
    return out


def update_table(csv_path: Path, pop_2021: dict[str, dict[str, str | float]], source_name: str) -> tuple[list[dict[str, str]], list[str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    updated_count = 0
    for row in rows:
        if int(row["year"]) == 2021 and row["join_status"] == "matched":
            code = row["region_code"].strip()
            matched = pop_2021.get(code)
            if matched:
                pop = float(matched["population"])
                row["resident_population"] = f"{round(pop, 3)}"
                row["population_source"] = source_name
                row["population_reference"] = "2021-12-31"
                row["crime_rate_per_100k"] = f"{round(float(row['crime_total_count']) / pop * 100000, 6)}"
                row["serious_crime_rate_per_100k"] = f"{round(float(row['serious_crime_count']) / pop * 100000, 6)}"
                row["violent_crime_rate_per_100k"] = f"{round(float(row['violent_crime_count']) / pop * 100000, 6)}"
                row["theft_rate_per_100k"] = f"{round(float(row['theft_count']) / pop * 100000, 6)}"
                updated_count += 1

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Updated {updated_count} rows (2021-12-31) in {csv_path.name}")
    return rows, fieldnames


def write_model_ready(rows: list[dict[str, str]], fieldnames: list[str], out_path: Path) -> int:
    ready = [
        r for r in rows
        if r["spatial_unit"] == "sigungu"
        and r["join_status"] == "matched"
        and str(r.get("next_year_crime_rate_per_100k", "")).strip() != ""
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ready)
    print(f"Wrote {len(ready)} model-ready rows to {out_path.name}")
    return len(ready)


def main() -> None:
    pop_2021_path = find_pop_file("202107_202112_*.csv")
    pop_2020_path = find_pop_file("202007_202012*(1).csv")

    pop_2021 = parse_dec_population(pop_2021_path, "2021년12월_계_총인구수")
    pop_2020 = parse_dec_population(pop_2020_path, "2020년12월_계_총인구수")

    # Save 2020-12-31 population reference table for future 2020 crime ingestion
    pop_2020_out = DATA_DIR / "population_2020_12_by_region.csv"
    with pop_2020_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["region_code", "region_name", "population_2020_12"])
        writer.writeheader()
        for code, info in sorted(pop_2020.items()):
            writer.writerow({
                "region_code": code,
                "region_name": info["name"],
                "population_2020_12": int(float(info["population"])),
            })
    print(f"Saved 2020-12-31 population table ({len(pop_2020)} regions) to {pop_2020_out.name}")

    # Update integrated & enriched tables
    int_rows, int_fields = update_table(DATA_DIR / "safety_region_year_integrated.csv", pop_2021, pop_2021_path.name)
    write_model_ready(int_rows, int_fields, DATA_DIR / "safety_region_year_model_ready.csv")

    enr_rows, enr_fields = update_table(DATA_DIR / "safety_region_year_enriched.csv", pop_2021, pop_2021_path.name)
    ready_count = write_model_ready(enr_rows, enr_fields, DATA_DIR / "safety_region_year_enriched_model_ready.csv")

    # Update summary note
    summary_path = DATA_DIR / "safety_region_year_integrated.summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["training_ready_rows"] = ready_count
        summary["population_2021_reference"] = "2021-12-31"
        summary["population_2020_12_regions_available"] = len(pop_2020)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
