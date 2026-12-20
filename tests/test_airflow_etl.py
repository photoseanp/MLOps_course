import csv
import json
from pathlib import Path

import pytest

from src.etl import extract_csv, load_results, transform_csv

HEADER = "PassengerId,Survived,Age,Fare,Embarked\n"


def test_pipeline(tmp_path: Path):
    source = tmp_path / "input.csv"
    source.write_text(
        HEADER + "1,0,20,10,S\n2,1,,30,\n2,1,,30,\n3,1,40,,C\n",
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    raw = extract_csv(source, staging)
    result = transform_csv(Path(raw), staging)
    first = load_results(result, tmp_path / "result")
    summary = json.loads(Path(first["summary_path"]).read_text())
    assert summary["rows_before"] == 4
    assert summary["rows_after"] == 3
    assert summary["duplicates_removed"] == 1
    assert summary["survival_rate"] == pytest.approx(2 / 3)
    with Path(first["csv_path"]).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[1]["Age"]) == 30
    assert float(rows[2]["Fare"]) == 20
    assert rows[1]["Embarked"] == "unknown"
    assert load_results(result, tmp_path / "result") == first


def test_empty_input(tmp_path: Path):
    raw = tmp_path / "empty.csv"
    raw.write_text(HEADER)
    result = transform_csv(raw, tmp_path / "stage")
    assert result["summary"]["rows_after"] == 0
    assert result["summary"]["survival_rate"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "wrong,header\n1,2\n",
        HEADER + "1,0,nan,10,S\n",
        HEADER + "1,0,,10,S\n",
        HEADER + "1,2,20,10,S\n",
        HEADER + "1,0,20,10,S,extra\n",
    ],
)
def test_reject_invalid(tmp_path: Path, text: str):
    raw = tmp_path / "bad.csv"
    raw.write_text(text)
    with pytest.raises(ValueError):
        transform_csv(raw, tmp_path / "stage")


def test_missing_source(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_csv(tmp_path / "missing.csv", tmp_path / "stage")
