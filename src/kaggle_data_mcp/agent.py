import json
import sqlite3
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
    connection = sqlite3.connect(":memory:")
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
    print(f"Selected dataset: \"{key}\" ({DATASETS[key]['description']})")
    return {"dataset_key": key}


def load_doc(state: AgentState) -> dict:
    """Fetch documentation text from doc_url to serve as a SQL knowledge layer."""
    doc_url = DATASETS[state["dataset_key"]].get("doc_url", "")
    if not doc_url:
        return {"doc_context": ""}
    print(f"Fetching documentation from {doc_url} ...")
    doc_text = fetch_doc_text(doc_url)
    return {"doc_context": doc_text}


def load_schema(state: AgentState) -> dict:
    """Download the dataset, load it into in-memory SQLite, build schema string."""
    global conn
    dataset = DATASETS[state["dataset_key"]]
    table_name = state["dataset_key"]
    print(f"Loading dataset: {dataset['description']} ...")
    df = load_dataset(dataset["id"], dataset.get("read_csv_params"))
    conn = build_sqlite_conn(df, table_name)
    return {"schema_info": build_schema_info(df, table_name)}


def generate_sql(state: AgentState) -> dict:
    """Generate a SQLite SQL query from the user question, schema, and doc context."""
    system = textwrap.dedent("""
        You are an expert SQL assistant. Given a database schema, optional dataset
        documentation explaining column meanings, and a user question, generate a
        single valid SQLite SQL query that answers the question.
        Return ONLY the raw SQL query — no markdown fences, no explanation, no extra text.
    """).strip()

    doc_section = ""
    if state.get("doc_context"):
        doc_section = (
            "\n\nDataset documentation (use this to understand column meanings):\n"
            + state["doc_context"][:2000]
            + "\n"
        )

    error_context = ""
    if state.get("error"):
        error_context = (
            f"\n\nThe previous SQL query failed:\n{state.get('sql_query', '')}"
            f"\nError: {state['error']}\nPlease fix the query."
        )

    human_content = (
        f"Schema:\n{state['schema_info']}"
        f"{doc_section}\n"
        f"Question: {state['user_query']}"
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

    return {"sql_query": raw_sql, "error": None}


def execute_sql(state: AgentState) -> dict:
    try:
        cursor = conn.cursor()
        cursor.execute(state["sql_query"])
        rows = cursor.fetchall()
        col_names = [desc[0] for desc in cursor.description]
        result_str = pd.DataFrame(rows, columns=col_names).to_string(index=False)
        return {"results": result_str, "error": None}
    except Exception as exc:
        return {
            "results": None,
            "error": str(exc),
            "retry_count": state["retry_count"] + 1,
        }


def format_answer(state: AgentState) -> dict:
    if state.get("error"):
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
# Router
# ---------------------------------------------------------------------------

def should_retry(state: AgentState) -> str:
    if state.get("error") is None:
        return "format_answer"
    if state["retry_count"] < 3:
        return "generate_sql"
    return "format_answer"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("select_dataset", select_dataset)
    builder.add_node("load_doc",       load_doc)
    builder.add_node("load_schema",    load_schema)
    builder.add_node("generate_sql",   generate_sql)
    builder.add_node("execute_sql",    execute_sql)
    builder.add_node("format_answer",  format_answer)

    builder.add_edge(START,            "select_dataset")
    builder.add_edge("select_dataset", "load_doc")
    builder.add_edge("load_doc",       "load_schema")
    builder.add_edge("load_schema",    "generate_sql")
    builder.add_edge("generate_sql",   "execute_sql")
    builder.add_conditional_edges("execute_sql", should_retry)
    builder.add_edge("format_answer",  END)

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
    }
    return graph.invoke(initial_state)
