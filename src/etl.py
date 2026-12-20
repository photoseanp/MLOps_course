"""CSV ETL independent of Airflow; synthetic Titanic-like demo schema."""

import csv
import json
import math
import shutil
from pathlib import Path
from statistics import median

NUMERIC = ("Age", "Fare")
REQUIRED = {"PassengerId", "Survived", "Age", "Fare", "Embarked"}


def extract_csv(source: Path, staging: Path) -> str:
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / "raw.csv"
    shutil.copyfile(source, target)
    return str(target)


def transform_csv(raw: Path, staging: Path) -> dict:
    with raw.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if len(columns) != len(set(columns)) or not REQUIRED <= set(columns):
            raise ValueError("Invalid CSV header")
        rows = list(reader)
    unique = []
    seen = set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed CSV row")
        cleaned = {col: row[col].strip() for col in columns}
        key = tuple(cleaned[col] for col in columns)
        if key not in seen:
            seen.add(key)
            unique.append(cleaned)
    medians = {}
    for col in NUMERIC:
        values = [float(row[col]) for row in unique if row[col]]
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite value in {col}")
        if unique and not values:
            raise ValueError(f"Cannot impute entirely empty column: {col}")
        medians[col] = median(values) if values else 0.0
    for row in unique:
        if row["Survived"] not in {"0", "1"}:
            raise ValueError("Survived must be 0 or 1")
        for col in columns:
            if not row[col]:
                row[col] = str(medians[col]) if col in NUMERIC else "unknown"
    staging.mkdir(parents=True, exist_ok=True)
    clean_path = staging / "clean.csv"
    with clean_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(unique)
    count = len(unique)
    survived = sum(row["Survived"] == "1" for row in unique)
    summary = {
        "rows_before": len(rows),
        "rows_after": count,
        "duplicates_removed": len(rows) - count,
        "survived_count": survived,
        "survival_rate": survived / count if count else 0.0,
    }
    return {"clean_path": str(clean_path), "summary": summary}


def load_results(transformed: dict, output: Path) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    final_csv = output / "titanic_clean.csv"
    final_json = output / "summary.json"
    shutil.copyfile(transformed["clean_path"], final_csv)
    final_json.write_text(
        json.dumps(transformed["summary"], indent=2) + "\n", encoding="utf-8"
    )
    return {"csv_path": str(final_csv), "summary_path": str(final_json)}
