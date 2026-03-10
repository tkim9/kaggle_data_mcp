"""Unit tests for agent module."""

import asyncio
import json
import sqlite3
import sys
from unittest.mock import MagicMock, patch

import pandas as pd

from kaggle_data_mcp.agent import (
    _execute_sql_for_query,
    _generate_sql_for_query,
    _run_single_subquery,
    build_schema_info,
    build_sqlite_conn,
    decompose_query,
    execute_subqueries,
    format_answer,
    logger as agent_logger,
)


# ---------------------------------------------------------------------------
# Existing tests
# ---------------------------------------------------------------------------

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


def test_build_sqlite_conn_allows_cross_thread_queries():
    """build_sqlite_conn returns a connection usable from worker threads."""
    df = pd.DataFrame({"id": [1, 2], "name": ["alice", "bob"]})
    conn = build_sqlite_conn(df, "users")

    async def run_query_in_worker_thread():
        def fetch_rows():
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users ORDER BY id")
            return cursor.fetchall()

        return await asyncio.to_thread(fetch_rows)

    try:
        rows = asyncio.run(run_query_in_worker_thread())
    finally:
        conn.close()

    assert rows == [(1, "alice"), (2, "bob")]


def test_agent_logger_writes_only_to_stderr():
    """Agent logger should not propagate to stdout-backed root handlers."""
    assert agent_logger.propagate is False
    assert agent_logger.handlers
    assert all(handler.stream is sys.stderr for handler in agent_logger.handlers)


# ---------------------------------------------------------------------------
# decompose_query tests
# ---------------------------------------------------------------------------

def _make_mock_llm_response(content: str) -> MagicMock:
    """Create a mock LLM response with the given content string."""
    mock_resp = MagicMock()
    mock_resp.content = content
    return mock_resp


def test_decompose_query_returns_list_of_sub_queries():
    """decompose_query parses a valid JSON array from the LLM into sub_queries."""
    state = {
        "user_query": "What are the top 5 pokemon?",
        "schema_info": "Table: pokedex\nColumns:\n  name: object",
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response('["q1", "q2"]')
        result = decompose_query(state)

    assert result["sub_queries"] == ["q1", "q2"]


def test_decompose_query_falls_back_on_invalid_json():
    """decompose_query falls back to [user_query] when LLM returns non-JSON."""
    state = {
        "user_query": "original question",
        "schema_info": "Table: t\nColumns:\n  a: int",
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("this is not json at all")
        result = decompose_query(state)

    assert result["sub_queries"] == ["original question"]


def test_decompose_query_falls_back_on_empty_array():
    """decompose_query falls back to [user_query] when LLM returns empty array."""
    state = {
        "user_query": "original question",
        "schema_info": "Table: t\nColumns:\n  a: int",
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("[]")
        result = decompose_query(state)

    assert result["sub_queries"] == ["original question"]


def test_decompose_query_caps_at_6():
    """decompose_query truncates sub-queries to a maximum of 6."""
    ten_queries = json.dumps([f"q{i}" for i in range(10)])
    state = {
        "user_query": "big question",
        "schema_info": "Table: t\nColumns:\n  a: int",
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response(ten_queries)
        result = decompose_query(state)

    assert len(result["sub_queries"]) == 6
    assert result["sub_queries"] == [f"q{i}" for i in range(6)]


# ---------------------------------------------------------------------------
# _generate_sql_for_query tests
# ---------------------------------------------------------------------------

def test_generate_sql_for_query_returns_sql_string():
    """_generate_sql_for_query returns the raw SQL from the LLM response."""
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("SELECT * FROM users")
        result = _generate_sql_for_query("list users", "Table: users", "doc text")

    assert result == "SELECT * FROM users"


def test_generate_sql_for_query_strips_markdown_fences():
    """_generate_sql_for_query removes markdown code fences from LLM output."""
    fenced = "```sql\nSELECT 1\n```"
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response(fenced)
        result = _generate_sql_for_query("count", "Table: t", "")

    assert result == "SELECT 1"
    assert "```" not in result


def test_generate_sql_for_query_includes_error_context():
    """_generate_sql_for_query passes error and failed SQL to the LLM prompt."""
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("SELECT 1")
        _generate_sql_for_query(
            "count", "Table: t", "", error="no such column", failed_sql="SELECT bad FROM t"
        )
        # Verify the human message includes error context
        call_args = mock_llm.invoke.call_args[0][0]
        human_msg = call_args[1].content
        assert "no such column" in human_msg
        assert "SELECT bad FROM t" in human_msg


# ---------------------------------------------------------------------------
# _execute_sql_for_query tests
# ---------------------------------------------------------------------------

def test_execute_sql_for_query_success():
    """_execute_sql_for_query returns results on valid SQL."""
    import kaggle_data_mcp.agent as agent_mod

    old_conn = agent_mod.conn
    try:
        test_conn = sqlite3.connect(":memory:")
        test_conn.execute("CREATE TABLE items (id INTEGER, name TEXT)")
        test_conn.execute("INSERT INTO items VALUES (1, 'apple'), (2, 'banana')")
        test_conn.commit()
        agent_mod.conn = test_conn

        result = _execute_sql_for_query("SELECT * FROM items ORDER BY id")

        assert result["error"] is None
        assert result["results"] is not None
        assert "apple" in result["results"]
        assert "banana" in result["results"]
    finally:
        test_conn.close()
        agent_mod.conn = old_conn


def test_execute_sql_for_query_error():
    """_execute_sql_for_query returns error dict on invalid SQL."""
    import kaggle_data_mcp.agent as agent_mod

    old_conn = agent_mod.conn
    try:
        test_conn = sqlite3.connect(":memory:")
        agent_mod.conn = test_conn

        result = _execute_sql_for_query("SELECT * FROM nonexistent_table")

        assert result["results"] is None
        assert result["error"] is not None
        assert "nonexistent_table" in result["error"]
    finally:
        test_conn.close()
        agent_mod.conn = old_conn


# ---------------------------------------------------------------------------
# execute_subqueries tests
# ---------------------------------------------------------------------------

def test_execute_subqueries_combines_results():
    """execute_subqueries fans out sub-queries and combines their results."""
    state = {
        "sub_queries": ["query A", "query B"],
        "schema_info": "Table: t",
        "doc_context": "docs",
    }

    def fake_generate(user_query, schema_info, doc_context, error=None, failed_sql=None):
        return f"SELECT '{user_query}'"

    def fake_execute(sql):
        return {"results": f"result for {sql}", "error": None}

    with patch("kaggle_data_mcp.agent._generate_sql_for_query", side_effect=fake_generate), \
         patch("kaggle_data_mcp.agent._execute_sql_for_query", side_effect=fake_execute):
        result = execute_subqueries(state)

    assert len(result["sub_results"]) == 2
    assert result["error"] is None
    assert result["results"] is not None
    # Both sub-queries should appear in combined results
    assert "query A" in result["results"]
    assert "query B" in result["results"]
    # Combined SQL should contain both statements
    assert "query A" in result["sql_query"]
    assert "query B" in result["sql_query"]


def test_execute_subqueries_partial_failure():
    """execute_subqueries reports success if at least one sub-query succeeds."""
    state = {
        "sub_queries": ["good query", "bad query"],
        "schema_info": "Table: t",
        "doc_context": "",
    }

    call_count = {"generate": 0}

    def fake_generate(user_query, schema_info, doc_context, error=None, failed_sql=None):
        call_count["generate"] += 1
        return f"SQL for {user_query}"

    def fake_execute(sql):
        if "bad query" in sql:
            return {"results": None, "error": "syntax error"}
        return {"results": "ok", "error": None}

    with patch("kaggle_data_mcp.agent._generate_sql_for_query", side_effect=fake_generate), \
         patch("kaggle_data_mcp.agent._execute_sql_for_query", side_effect=fake_execute):
        result = execute_subqueries(state)

    # error should be None because at least one succeeded
    assert result["error"] is None
    assert len(result["sub_results"]) == 2


def test_execute_subqueries_all_fail():
    """execute_subqueries sets error when all sub-queries fail."""
    state = {
        "sub_queries": ["bad1"],
        "schema_info": "Table: t",
        "doc_context": "",
    }

    def fake_generate(user_query, schema_info, doc_context, error=None, failed_sql=None):
        return "BAD SQL"

    def fake_execute(sql):
        return {"results": None, "error": "table not found"}

    with patch("kaggle_data_mcp.agent._generate_sql_for_query", side_effect=fake_generate), \
         patch("kaggle_data_mcp.agent._execute_sql_for_query", side_effect=fake_execute):
        result = execute_subqueries(state)

    assert result["error"] is not None
    assert "table not found" in result["error"]


# ---------------------------------------------------------------------------
# format_answer tests
# ---------------------------------------------------------------------------

def test_format_answer_with_multiple_sub_results():
    """format_answer asks the LLM to synthesize when there are multiple sub_results."""
    state = {
        "user_query": "Compare A and B",
        "sql_query": "SELECT ...",
        "results": "combined",
        "error": None,
        "sub_results": [
            {"sub_query": "q1", "sql_query": "SQL1", "results": "res1", "error": None},
            {"sub_query": "q2", "sql_query": "SQL2", "results": "res2", "error": None},
        ],
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("Synthesized answer")
        result = format_answer(state)

    # Verify the prompt asked for synthesis
    call_args = mock_llm.invoke.call_args[0][0]
    human_msg = call_args[0].content
    assert "Synthesize" in human_msg
    assert "q1" in human_msg
    assert "q2" in human_msg
    assert result["final_answer"] == "Synthesized answer"


def test_format_answer_with_single_sub_result_uses_standard_path():
    """format_answer with a single sub_result uses the standard single-query path."""
    state = {
        "user_query": "How many rows?",
        "sql_query": "SELECT COUNT(*) FROM t",
        "results": "10",
        "error": None,
        "sub_results": [
            {"sub_query": "How many rows?", "sql_query": "SELECT COUNT(*) FROM t",
             "results": "10", "error": None},
        ],
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("There are 10 rows.")
        result = format_answer(state)

    call_args = mock_llm.invoke.call_args[0][0]
    human_msg = call_args[0].content
    # Single sub_result should NOT trigger synthesis path
    assert "Synthesize" not in human_msg
    assert result["final_answer"] == "There are 10 rows."


def test_format_answer_with_error_and_no_sub_results():
    """format_answer explains failure when there is an error and no sub_results."""
    state = {
        "user_query": "broken query",
        "sql_query": "BAD SQL",
        "results": None,
        "error": "syntax error near BAD",
        "sub_results": [],
    }
    with patch("kaggle_data_mcp.agent.llm") as mock_llm:
        mock_llm.invoke.return_value = _make_mock_llm_response("Sorry, could not answer.")
        result = format_answer(state)

    call_args = mock_llm.invoke.call_args[0][0]
    human_msg = call_args[0].content
    assert "unable to answer" in human_msg
    assert "syntax error near BAD" in human_msg
    assert result["final_answer"] == "Sorry, could not answer."


# ---------------------------------------------------------------------------
# _run_single_subquery tests
# ---------------------------------------------------------------------------

def test_run_single_subquery_retries_on_error():
    """_run_single_subquery retries up to 3 times, passing error context to generate."""
    generate_calls = []

    def fake_generate(user_query, schema_info, doc_context, error=None, failed_sql=None):
        generate_calls.append({"error": error, "failed_sql": failed_sql})
        return "SELECT 1"

    call_count = {"execute": 0}

    def fake_execute(sql):
        call_count["execute"] += 1
        if call_count["execute"] < 3:
            return {"results": None, "error": f"fail #{call_count['execute']}"}
        return {"results": "success", "error": None}

    with patch("kaggle_data_mcp.agent._generate_sql_for_query", side_effect=fake_generate), \
         patch("kaggle_data_mcp.agent._execute_sql_for_query", side_effect=fake_execute):
        sem = asyncio.Semaphore(1)
        result = asyncio.run(_run_single_subquery("test q", "schema", "doc", sem))

    assert result["error"] is None
    assert result["results"] == "success"
    # First call has no error, subsequent calls have error context
    assert generate_calls[0]["error"] is None
    assert generate_calls[1]["error"] == "fail #1"
    assert generate_calls[2]["error"] == "fail #2"


def test_run_single_subquery_returns_error_after_3_failures():
    """_run_single_subquery returns error after exhausting 3 retries."""
    def fake_generate(user_query, schema_info, doc_context, error=None, failed_sql=None):
        return "BAD SQL"

    def fake_execute(sql):
        return {"results": None, "error": "always fails"}

    with patch("kaggle_data_mcp.agent._generate_sql_for_query", side_effect=fake_generate), \
         patch("kaggle_data_mcp.agent._execute_sql_for_query", side_effect=fake_execute):
        sem = asyncio.Semaphore(1)
        result = asyncio.run(_run_single_subquery("test q", "schema", "doc", sem))

    assert result["results"] is None
    assert result["error"] == "always fails"
    assert result["sql_query"] == "BAD SQL"
