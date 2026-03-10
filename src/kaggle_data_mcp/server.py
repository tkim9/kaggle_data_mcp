import io
import json
import logging
import sys

import pandas as pd
from dotenv import load_dotenv
from fastmcp import FastMCP

from kaggle_data_mcp.agent import build_schema_info, load_dataset, run_query
from kaggle_data_mcp.data_config import DATASETS

load_dotenv()


def _build_stderr_logger(name: str) -> logging.Logger:
    """Create a logger that always writes to stderr."""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


logger = _build_stderr_logger("kaggle_data_mcp")

mcp = FastMCP("kaggle-data-mcp")

def _build_query_payload(result: dict) -> dict:
    """Normalize LangGraph output into a stable MCP response payload."""
    return {
        "final_answer": result.get("final_answer") or "No answer generated.",
        "data_results": result.get("results"),
        "sql_query": result.get("sql_query"),
        "dataset_key": result.get("dataset_key"),
        "error": result.get("error"),
    }


def _to_csv_string(data_results: str | None) -> str:
    """Parse fixed-width data_results into a CSV string (headers + rows).

    Raises ValueError if data_results is empty or None.
    """
    if not data_results:
        raise ValueError("No data results to export")

    df = pd.read_fwf(io.StringIO(data_results))
    return df.to_csv(index=False)


@mcp.tool()
def query_dataset(question: str, output_format: str = "json") -> str:
    """Ask a natural-language question against the most relevant Kaggle dataset.
    The agent selects the dataset automatically, downloads it, converts your question
    to SQL, executes it, and returns a JSON string with:
    final_answer, data_results, sql_query, dataset_key, and error.
    The data_results field returns full rows and can be large.

    Args:
        question: Natural-language question to answer.
        output_format: Response format — "json" (default) or "csv".
            When "csv", the response includes a csv_content field with
            the raw CSV string (headers + rows) that can be written directly to a file.
    """
    try:
        result = run_query(question)
        payload = _build_query_payload(result)

        fmt = output_format.strip().lower()
        if fmt == "csv":
            try:
                payload["csv_content"] = _to_csv_string(payload.get("data_results"))
            except ValueError as csv_exc:
                logger.warning("CSV export failed: %s", csv_exc)
                payload["csv_export_error"] = str(csv_exc)
        elif fmt != "json":
            payload["format_warning"] = (
                f"Unrecognized output_format '{output_format}'. Returning JSON."
            )

        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:
        logger.exception("query_dataset failed")
        return json.dumps(
            {
                "final_answer": "I was unable to answer due to an internal error.",
                "data_results": None,
                "sql_query": None,
                "dataset_key": None,
                "error": str(exc),
            },
            ensure_ascii=False,
        )


@mcp.tool()
def list_datasets() -> str:
    """List all available Kaggle datasets with their keys and descriptions."""
    lines = [f"- {key}: {v['description']}" for key, v in DATASETS.items()]
    return "\n".join(lines)


@mcp.tool()
def get_dataset_schema(dataset_key: str) -> str:
    """Download a specific dataset and return its schema (table name, column names/types, and 3 sample rows).
    Use list_datasets() first to see valid dataset keys.
    """
    if dataset_key not in DATASETS:
        valid = ", ".join(DATASETS.keys())
        return f"Error: unknown dataset key '{dataset_key}'. Valid keys: {valid}"
    try:
        ds = DATASETS[dataset_key]
        df = load_dataset(ds["id"], ds.get("read_csv_params"))
        return build_schema_info(df, dataset_key)
    except Exception as exc:
        logger.exception("get_dataset_schema failed")
        return f"Error loading schema for '{dataset_key}': {exc}"


def run() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    run()
