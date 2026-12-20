"""Three-task local ETL with run-isolated files; no training dependencies."""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

from src.etl import extract_csv, load_results, transform_csv


@dag(
    dag_id="simple_titanic_etl",
    start_date=datetime(2025, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10)},
    tags=["mlops", "hw15", "etl"],
)
def simple_titanic_etl():
    @task
    def extract():
        run = quote(get_current_context()["run_id"], safe="")
        output = Path(os.environ["ETL_OUTPUT_DIR"]) / run
        raw = extract_csv(Path(os.environ["ETL_INPUT_PATH"]), output / "staging")
        return {"raw": raw, "output": str(output)}

    @task
    def transform(extracted: dict):
        output = Path(extracted["output"])
        result = transform_csv(Path(extracted["raw"]), output / "staging")
        result["output"] = str(output)
        return result

    @task
    def load(transformed: dict):
        return load_results(transformed, Path(transformed["output"]))

    load(transform(extract()))


simple_titanic_etl()
