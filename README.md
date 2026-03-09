# kaggle-data-mcp

A natural-language query agent for Kaggle datasets, exposed as an MCP server for Claude Desktop.

Ask questions in plain English — the agent picks the right dataset, converts your question to SQL, runs it, and returns a human-readable answer.

---

## How it works

```
User question
     │
     ▼
select_dataset   — LLM matches question to the best dataset by description
     │
     ▼
load_doc         — Fetches dataset documentation from Kaggle for column context
     │
     ▼
load_schema      — Downloads CSV, loads into in-memory SQLite, extracts schema
     │
     ▼
generate_sql     — LLM generates SQL using schema + documentation
     │
     ▼
execute_sql      — Runs SQL; on error retries generate_sql up to 3×
     │
     ▼
format_answer    — LLM summarises results into a natural-language answer
```

---

## MCP tools

| Tool | Description |
|---|---|
| `query_dataset(question)` | Ask any question — the agent handles the rest |
| `list_datasets()` | See all available datasets |
| `get_dataset_schema(key)` | Inspect columns and sample rows for a dataset |

---

## Setup

**1. Clone and install dependencies**

```bash
git clone https://github.com/your-username/kaggle-data-mcp
cd kaggle-data-mcp
uv sync
```

**2. Set up credentials**

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

You also need Kaggle credentials configured for `kagglehub` (typically `~/.kaggle/kaggle.json`).

**3. Add to Claude Desktop**

In `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "kaggle-data-mcp": {
      "command": "/Users/your-username/.pyenv/shims/uv",
      "args": [
        "--directory", "/path/to/kaggle-data-mcp",
        "run", "kaggle-mcp"
      ],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

Restart Claude Desktop. The three tools will appear automatically.

---

## CLI usage

```bash
uv run python main.py "What is the average age of online shoppers?"
uv run python main.py "How many customers prefer online vs in-store shopping?"
```

---

## Tests

```bash
uv run pytest tests -v                    # all
uv run pytest tests/unit -v               # unit only
uv run pytest tests/integration -v -m integration   # integration only (network/API)
```

---

## Adding datasets

Edit `data_config.py`:

```python
DATASETS = {
    "shopping": {
        "description": "Online vs In-Store Shopping Behaviour Dataset",
        "id": "shree0910/online-vs-in-store-shopping-behaviour-dataset",
        "doc_url": "https://www.kaggle.com/datasets/shree0910/online-vs-in-store-shopping-behaviour-dataset/data"
    },
    # Add more datasets here — key becomes the SQL table name
}
```

The `select_dataset` node uses the `description` field to route user queries automatically.

---

## Project structure

```
kaggle-data-mcp/
├── agent.py          # LangGraph pipeline (run_query public API)
├── server.py         # FastMCP server
├── main.py           # CLI wrapper
├── data_config.py    # Dataset registry
├── CLAUDE.md         # AI agent instructions
└── .claude/
    └── agents/
        ├── mcp-tool-editor.md
        ├── agent-pipeline-editor.md
        └── dataset-config-manager.md
```

## Tech stack

- [LangGraph](https://github.com/langchain-ai/langgraph) — agent graph
- [FastMCP](https://github.com/jlowin/fastmcp) — MCP server
- [langchain-anthropic](https://github.com/langchain-ai/langchain) — Claude integration
- [kagglehub](https://github.com/Kaggle/kagglehub) — dataset downloads
- [pandas](https://pandas.pydata.org/) + SQLite — data layer
