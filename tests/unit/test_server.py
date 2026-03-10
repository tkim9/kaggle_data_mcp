"""Unit tests for server module."""

import json
import sys
from unittest.mock import patch

import pytest

from kaggle_data_mcp.data_config import DATASETS
from kaggle_data_mcp.server import (
    _to_csv_string,
    get_dataset_schema,
    logger as server_logger,
    list_datasets,
    query_dataset,
)


def test_list_datasets():
    """list_datasets returns non-empty string with all dataset keys."""
    result = list_datasets()
    assert isinstance(result, str)
    assert len(result) > 0
    for key in DATASETS:
        assert key in result
        assert DATASETS[key]["description"] in result


def test_server_logger_writes_only_to_stderr():
    """Server logger should not propagate to stdout-backed root handlers."""
    assert server_logger.propagate is False
    assert server_logger.handlers
    assert all(handler.stream is sys.stderr for handler in server_logger.handlers)


def test_get_dataset_schema_invalid_key():
    """get_dataset_schema returns error for unknown key."""
    result = get_dataset_schema("nonexistent_key_xyz")
    assert "Error" in result
    assert "nonexistent_key_xyz" in result
    valid = ", ".join(DATASETS.keys())
    assert valid in result


def test_query_dataset_returns_valid_json():
    """query_dataset returns valid JSON with expected keys."""
    mock_result = {
        "final_answer": "42",
        "results": "col1\nval1",
        "sql_query": "SELECT 1",
        "dataset_key": "pokedex",
        "error": None,
    }
    with patch("kaggle_data_mcp.server.run_query", return_value=mock_result):
        result = query_dataset("How many pokemon?")
    data = json.loads(result)
    assert "final_answer" in data
    assert "data_results" in data
    assert "sql_query" in data
    assert "dataset_key" in data
    assert "error" in data


# ---------------------------------------------------------------------------
# CSV export feature tests
# ---------------------------------------------------------------------------

MOCK_RESULT_WITH_DATA = {
    "final_answer": "There are 3 rows.",
    "results": "  name   age\n  alice  30\n  bob    25\n  carol  35",
    "sql_query": "SELECT name, age FROM users",
    "dataset_key": "test_ds",
    "error": None,
}

MOCK_RESULT_NO_DATA = {
    "final_answer": "No rows found.",
    "results": None,
    "sql_query": "SELECT * FROM empty",
    "dataset_key": "test_ds",
    "error": None,
}


def test_query_dataset_default_format_no_csv_content():
    """Default output_format='json' does not include csv_content."""
    with patch("kaggle_data_mcp.server.run_query", return_value=MOCK_RESULT_WITH_DATA):
        result = query_dataset("some question")
    data = json.loads(result)
    assert "csv_content" not in data
    assert "csv_export_error" not in data
    assert "format_warning" not in data


def test_query_dataset_csv_returns_csv_content():
    """CSV format includes csv_content with raw CSV string."""
    with patch("kaggle_data_mcp.server.run_query", return_value=MOCK_RESULT_WITH_DATA):
        result = query_dataset("some question", output_format="csv")
    data = json.loads(result)

    assert "csv_content" in data
    csv_text = data["csv_content"]
    assert "alice" in csv_text
    assert "bob" in csv_text
    # Should be valid CSV with header + data rows
    lines = csv_text.strip().split("\n")
    assert len(lines) == 4  # header + 3 data rows


def test_query_dataset_csv_no_data_returns_error():
    """CSV export with None data_results returns csv_export_error."""
    with patch("kaggle_data_mcp.server.run_query", return_value=MOCK_RESULT_NO_DATA):
        result = query_dataset("some question", output_format="csv")
    data = json.loads(result)

    assert "csv_content" not in data
    assert "csv_export_error" in data
    assert "No data results" in data["csv_export_error"]


def test_query_dataset_csv_empty_string_returns_error():
    """CSV export with empty-string data_results returns csv_export_error."""
    mock_empty = {**MOCK_RESULT_WITH_DATA, "results": ""}
    with patch("kaggle_data_mcp.server.run_query", return_value=mock_empty):
        result = query_dataset("some question", output_format="csv")
    data = json.loads(result)

    assert "csv_content" not in data
    assert "csv_export_error" in data


def test_query_dataset_invalid_format_returns_warning():
    """Unrecognized output_format returns JSON with format_warning."""
    with patch("kaggle_data_mcp.server.run_query", return_value=MOCK_RESULT_WITH_DATA):
        result = query_dataset("some question", output_format="xml")
    data = json.loads(result)

    assert "format_warning" in data
    assert "xml" in data["format_warning"]
    assert "final_answer" in data
    assert "csv_content" not in data


def test_query_dataset_csv_format_case_insensitive():
    """CSV format matching is case-insensitive and strips whitespace."""
    with patch("kaggle_data_mcp.server.run_query", return_value=MOCK_RESULT_WITH_DATA):
        result = query_dataset("some question", output_format="  CSV  ")
    data = json.loads(result)

    assert "csv_content" in data


def test_to_csv_string_none_raises_value_error():
    """_to_csv_string raises ValueError when data_results is None."""
    with pytest.raises(ValueError, match="No data results"):
        _to_csv_string(None)


def test_to_csv_string_returns_valid_csv():
    """_to_csv_string parses fixed-width data and returns valid CSV."""
    fwf_data = "  name   age\n  alice  30\n  bob    25"
    csv_text = _to_csv_string(fwf_data)

    lines = csv_text.strip().split("\n")
    assert len(lines) == 3  # header + 2 data rows
    assert "name" in lines[0]
    assert "alice" in csv_text
