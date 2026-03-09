"""Unit tests for server module."""

import json
from unittest.mock import patch

from kaggle_data_mcp.data_config import DATASETS
from kaggle_data_mcp.server import get_dataset_schema, list_datasets, query_dataset


def test_list_datasets():
    """list_datasets returns non-empty string with all dataset keys."""
    result = list_datasets()
    assert isinstance(result, str)
    assert len(result) > 0
    for key in DATASETS:
        assert key in result
        assert DATASETS[key]["description"] in result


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
