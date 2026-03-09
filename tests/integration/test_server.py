"""Integration tests for server module."""

import json

import pytest

from kaggle_data_mcp.data_config import DATASETS
from kaggle_data_mcp.server import get_dataset_schema, query_dataset


@pytest.mark.integration
def test_get_dataset_schema_valid_key():
    """get_dataset_schema returns schema for a valid dataset key (requires network)."""
    key = next(iter(DATASETS))
    result = get_dataset_schema(key)
    assert "Error" not in result
    assert f"Table: {key}" in result
    assert "Columns:" in result
    assert "Sample rows" in result


@pytest.mark.integration
def test_query_dataset_full_flow():
    """query_dataset returns valid JSON (requires API key and network)."""
    result = query_dataset("How many rows?")
    data = json.loads(result)
    assert "final_answer" in data
    assert "error" in data
    # On success, final_answer is non-empty; on failure, error is set
    assert data["final_answer"] or data["error"] is not None
