"""Unit tests for agent module."""

import pandas as pd

from kaggle_data_mcp.agent import build_schema_info, build_sqlite_conn


def test_build_schema_info():
    """build_schema_info returns table name, columns, and sample rows."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result = build_schema_info(df, "test_table")
    assert "Table: test_table" in result
    assert "a:" in result
    assert "b:" in result
    assert "1" in result and "x" in result


def test_build_sqlite_conn():
    """build_sqlite_conn creates in-memory SQLite with data."""
    df = pd.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    conn = build_sqlite_conn(df, "users")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
    rows = cursor.fetchall()
    conn.close()
    assert rows == [(1, "alice"), (2, "bob")]
