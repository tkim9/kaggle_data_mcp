import asyncio
import concurrent.futures
import json
import logging
import sqlite3
import sys
import textwrap
from pathlib import Path
from typing import Optional

import kagglehub
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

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


logger = _build_stderr_logger("kaggle_data_mcp.agent")

# Single LLM instance shared across nodes
llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# SQLite connection assigned inside load_schema node; captured by execute_sql closure
conn: Optional[sqlite3.Connection] = None


class AgentState(TypedDict):
    user_query: str
    dataset_key: str   # key from DATASETS matched by select_dataset
    doc_context: str   # text fetched from doc_url, used as SQL knowledge layer
    schema_info: str
    sql_query: str
    results: Optional[str]
    error: Optional[str]
    retry_count: int
    final_answer: str
    sub_queries: list[str]
    sub_results: list[dict]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_dataset(dataset_id: str, read_csv_params: Optional[dict] = None) -> pd.DataFrame:
    path = kagglehub.dataset_download(dataset_id)
    csv_files = sorted(Path(path).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in dataset path: {path}")
    csv_path = csv_files[0]
    if read_csv_params is not None:
        return pd.read_csv(csv_path, **read_csv_params)
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {csv_path} with any supported encoding")


def build_sqlite_conn(df: pd.DataFrame, table_name: str) -> sqlite3.Connection:
    # Queries run via asyncio worker threads, so the shared in-memory connection
    # must allow cross-thread access. Access is still serialized with a semaphore.
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql(table_name, connection, index=False, if_exists="replace")
    return connection


def build_schema_info(df: pd.DataFrame, table_name: str) -> str:
    col_info = "\n".join(
        f"  {col}: {dtype}" for col, dtype in zip(df.columns, df.dtypes)
    )
    preview = df.head(3).to_string(index=False)
    return (
        f"Table: {table_name}\n"
        f"Columns:\n{col_info}\n\n"
        f"Sample rows (first 3):\n{preview}"
    )


def fetch_doc_text(url: str) -> str:
    """Fetch dataset documentation from a URL.

    For Kaggle pages, tries to extract the embedded __NEXT_DATA__ JSON which
    contains dataset descriptions and column metadata. Falls back to stripping
    visible HTML text.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; DataAgent/1.0)"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Kaggle embeds rich metadata as JSON in a <script id="__NEXT_DATA__"> tag
        next_data_tag = soup.find("script", {"id": "__NEXT_DATA__"})
        if next_data_tag:
            data = json.loads(next_data_tag.string)
            texts: list[str] = []

            def extract_strings(obj: object, depth: int = 0) -> None:
                if depth > 12:
                    return
                if isinstance(obj, str) and len(obj) > 30:
                    texts.append(obj)
                elif isinstance(obj, dict):
                    for v in obj.values():
                        extract_strings(v, depth + 1)
                elif isinstance(obj, list):
                    for item in obj[:30]:
                        extract_strings(item, depth + 1)

            extract_strings(data)
            if texts:
                return "\n".join(texts[:120])

        # Fallback: strip scripts/styles and return visible text
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)[:4000]

    except Exception as exc:
        return f"(Could not load documentation: {exc})"


# ---------------------------------------------------------------------------
# Standalone SQL helpers (used by async sub-query execution)
# ---------------------------------------------------------------------------

def _generate_sql_for_query(
    user_query: str,
    schema_info: str,
    doc_context: str,
    error: str | None = None,
    failed_sql: str | None = None,
) -> str:
    """Generate a SQLite SQL query string from a user question, schema, and doc context."""
    system = textwrap.dedent("""
        You are an expert SQL assistant. Given a database schema, optional dataset
        documentation explaining column meanings, and a user question, generate a
        single valid SQLite SQL query that answers the question.
        Return ONLY the raw SQL query — no markdown fences, no explanation, no extra text.
    """).strip()

    doc_section = ""
    if doc_context:
        doc_section = (
            "\n\nDataset documentation (use this to understand column meanings):\n"
            + doc_context[:2000]
            + "\n"
        )

    error_context = ""
    if error:
        error_context = (
            f"\n\nThe previous SQL query failed:\n{failed_sql or ''}"
            f"\nError: {error}\nPlease fix the query."
        )

    human_content = (
        f"Schema:\n{schema_info}"
        f"{doc_section}\n"
        f"Question: {user_query}"
        f"{error_context}"
    )

    messages = [SystemMessage(content=system), HumanMessage(content=human_content)]
    response = llm.invoke(messages)
    raw_sql = response.content.strip()

    # Strip accidental markdown fences
    if raw_sql.startswith("```"):
        lines = raw_sql.splitlines()
        inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        raw_sql = "\n".join(inner).strip()

    return raw_sql


def _execute_sql_for_query(sql: str) -> dict:
    """Execute a SQL query against the module-level conn. Returns {"results": ..., "error": ...}."""
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        col_names = [desc[0] for desc in cursor.description]
        result_str = pd.DataFrame(rows, columns=col_names).to_string(index=False)
        return {"results": result_str, "error": None}
    except Exception as exc:
        return {"results": None, "error": str(exc)}


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def select_dataset(state: AgentState) -> dict:
    """Match the user query to the most relevant dataset using its description."""
    descriptions = "\n".join(
        f'- key: "{k}" | description: "{v["description"]}"'
        for k, v in DATASETS.items()
    )
    messages = [
        SystemMessage(content=textwrap.dedent("""
            You are a dataset selector. Given a user query and a list of available
            datasets with descriptions, return ONLY the key of the most relevant dataset.
            Output exactly one key string with no extra text or punctuation.
        """).strip()),
        HumanMessage(content=(
            f"Available datasets:\n{descriptions}\n\n"
            f"User query: {state['user_query']}"
        )),
    ]
    response = llm.invoke(messages)
    key = response.content.strip().strip('"')
    if key not in DATASETS:
        key = next(iter(DATASETS))
    logger.info("Selected dataset: \"%s\" (%s)", key, DATASETS[key]['description'])
    return {"dataset_key": key}


def load_doc(state: AgentState) -> dict:
    """Fetch documentation text from doc_url to serve as a SQL knowledge layer."""
    doc_url = DATASETS[state["dataset_key"]].get("doc_url", "")
    if not doc_url:
        return {"doc_context": ""}
    logger.info("Fetching documentation from %s ...", doc_url)
    doc_text = fetch_doc_text(doc_url)
    return {"doc_context": doc_text}


def load_schema(state: AgentState) -> dict:
    """Download the dataset, load it into in-memory SQLite, build schema string."""
    global conn
    dataset = DATASETS[state["dataset_key"]]
    table_name = state["dataset_key"]
    logger.info("Loading dataset: %s ...", dataset['description'])
    df = load_dataset(dataset["id"], dataset.get("read_csv_params"))
    conn = build_sqlite_conn(df, table_name)
    return {"schema_info": build_schema_info(df, table_name)}


def decompose_query(state: AgentState) -> dict:
    """Decompose the user query into sub-queries if needed."""
    system = textwrap.dedent("""
        You are a query decomposition expert. Given a user question and a database
        schema, decide if the question requires multiple SQL queries to answer
        comprehensively. If yes, return a JSON array of sub-question strings.
        If no, return a JSON array with the original question as the only element.
        Return ONLY a JSON array, no extra text.
    """).strip()

    human_content = (
        f"Schema:\n{state['schema_info']}\n\n"
        f"User question: {state['user_query']}"
    )

    messages = [SystemMessage(content=system), HumanMessage(content=human_content)]
    response = llm.invoke(messages)

    try:
        sub_queries = json.loads(response.content.strip())
        if not isinstance(sub_queries, list) or len(sub_queries) == 0:
            sub_queries = [state["user_query"]]
    except (json.JSONDecodeError, TypeError):
        sub_queries = [state["user_query"]]

    # Cap at 6 sub-queries
    sub_queries = sub_queries[:6]
    logger.info("Decomposed into %d sub-queries: %s", len(sub_queries), sub_queries)
    return {"sub_queries": sub_queries}


async def _run_single_subquery(
    sub_query: str,
    schema_info: str,
    doc_context: str,
    db_semaphore: asyncio.Semaphore,
) -> dict:
    """Run a single sub-query with up to 3 retry attempts."""
    error, failed_sql = None, None
    sql = ""
    for attempt in range(3):
        sql = await asyncio.to_thread(
            _generate_sql_for_query, sub_query, schema_info, doc_context, error, failed_sql
        )
        async with db_semaphore:
            result = await asyncio.to_thread(_execute_sql_for_query, sql)
        if result["error"] is None:
            return {"sub_query": sub_query, "sql_query": sql, "results": result["results"], "error": None}
        error = result["error"]
        failed_sql = sql
    return {"sub_query": sub_query, "sql_query": sql, "results": None, "error": error}


def _run_async(coro):
    """Run a coroutine, handling both sync and async calling contexts.

    When called from within a running event loop (e.g. FastMCP), spins up
    a new thread with its own loop so asyncio.run() doesn't conflict.
    """
    try:
        asyncio.get_running_loop()
        # Already inside an event loop — run in a separate thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        # No running loop — safe to call asyncio.run directly
        return asyncio.run(coro)


def execute_subqueries(state: AgentState) -> dict:
    """Execute all sub-queries concurrently with async gather."""
    db_semaphore = asyncio.Semaphore(1)

    async def _run_all():
        tasks = [
            _run_single_subquery(sq, state["schema_info"], state["doc_context"], db_semaphore)
            for sq in state["sub_queries"]
        ]
        return await asyncio.gather(*tasks)

    sub_results = _run_async(_run_all())

    # Build backward-compatible fields
    sql_parts = []
    result_parts = []
    last_error = None
    any_success = False

    for sr in sub_results:
        sql_parts.append(sr["sql_query"])
        if sr["error"] is None:
            any_success = True
            result_parts.append(
                f'--- Sub-query: "{sr["sub_query"]}" ---\n'
                f"SQL: {sr['sql_query']}\n"
                f"Results:\n{sr['results']}"
            )
        else:
            last_error = sr["error"]
            result_parts.append(
                f'--- Sub-query: "{sr["sub_query"]}" ---\n'
                f"SQL: {sr['sql_query']}\n"
                f"Error: {sr['error']}"
            )

    combined_sql = "\n\n---\n\n".join(sql_parts)
    combined_results = "\n\n".join(result_parts) if result_parts else None
    combined_error = None if any_success else last_error

    return {
        "sub_results": list(sub_results),
        "sql_query": combined_sql,
        "results": combined_results,
        "error": combined_error,
    }


def format_answer(state: AgentState) -> dict:
    sub_results = state.get("sub_results", [])

    if sub_results and len(sub_results) > 1:
        # Multi sub-query: synthesize results
        parts = []
        for sr in sub_results:
            if sr["error"] is None:
                parts.append(
                    f'Sub-query: "{sr["sub_query"]}"\n'
                    f"SQL: {sr['sql_query']}\n"
                    f"Results:\n{sr['results']}"
                )
            else:
                parts.append(
                    f'Sub-query: "{sr["sub_query"]}"\n'
                    f"SQL: {sr['sql_query']}\n"
                    f"Error: {sr['error']}"
                )
        combined = "\n\n---\n\n".join(parts)
        human_content = (
            f"The user asked: {state['user_query']}\n\n"
            f"The following sub-queries were executed:\n\n{combined}\n\n"
            f"Synthesize these sub-query results into a comprehensive answer."
        )
    elif state.get("error"):
        human_content = (
            f"The user asked: {state['user_query']}\n\n"
            f"SQL execution failed after retries. Last error: {state['error']}\n"
            f"Please explain that you were unable to answer and why."
        )
    else:
        human_content = (
            f"The user asked: {state['user_query']}\n\n"
            f"SQL query used:\n{state['sql_query']}\n\n"
            f"Query results:\n{state['results']}\n\n"
            f"Provide a clear, concise natural-language answer based on the results."
        )

    response = llm.invoke([HumanMessage(content=human_content)])
    return {"final_answer": response.content.strip()}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("select_dataset",     select_dataset)
    builder.add_node("load_doc",           load_doc)
    builder.add_node("load_schema",        load_schema)
    builder.add_node("decompose_query",    decompose_query)
    builder.add_node("execute_subqueries", execute_subqueries)
    builder.add_node("format_answer",      format_answer)

    builder.add_edge(START,                "select_dataset")
    builder.add_edge("select_dataset",     "load_doc")
    builder.add_edge("load_doc",           "load_schema")
    builder.add_edge("load_schema",        "decompose_query")
    builder.add_edge("decompose_query",    "execute_subqueries")
    builder.add_edge("execute_subqueries", "format_answer")
    builder.add_edge("format_answer",      END)

    return builder.compile()


def run_query(question: str) -> dict:
    """Run the full LangGraph pipeline for a natural-language question.
    Returns the final state dict with keys: dataset_key, sql_query, results, final_answer, error.
    """
    graph = build_graph()
    initial_state: AgentState = {
        "user_query":   question,
        "dataset_key":  "",
        "doc_context":  "",
        "schema_info":  "",
        "sql_query":    "",
        "results":      None,
        "error":        None,
        "retry_count":  0,
        "final_answer": "",
        "sub_queries":  [],
        "sub_results":  [],
    }
    return graph.invoke(initial_state)
