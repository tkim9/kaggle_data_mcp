# CLAUDE.md — kaggle-data-mcp

## Before starting any non-trivial task

Unless the task is a simple, single-file edit (typo fix, adding a dataset entry, updating a docstring), you MUST pause and ask clarifying questions before writing any code.

### How to ask questions

Use the `AskUserQuestion` tool with **2–4 focused questions**. For each question:
- Present **2–4 concrete options** with brief trade-off descriptions
- Mark the recommended option with **(Recommended)**
- Keep options mutually exclusive and meaningful

Example topics to clarify:
- Where should the logic live? (`agent.py` vs `server.py` vs a new file)
- Should this be a new LangGraph node or extend an existing one?
- Sync or async implementation?
- New MCP tool or extend an existing one?
- Should this be data-driven via `data_config.py` or hardcoded?

### What counts as non-trivial

Ask questions if the task involves any of:
- Adding or removing a LangGraph node
- Adding or modifying an MCP tool in `server.py`
- Changing `AgentState` fields
- Adding a new file
- Touching more than 2 files
- Introducing a new dependency
- Any architectural decision with multiple valid approaches

---

## Project structure

- `agent.py` — LangGraph pipeline (`run_query(question) -> dict` is the public API)
- `server.py` — FastMCP server; 3 tools: `query_dataset`, `list_datasets`, `get_dataset_schema`
- `data_config.py` — `DATASETS` dict; keys used as SQLite table names
- `main.py` — CLI wrapper; calls `agent.run_query()`

## Graph topology

```
START → select_dataset → load_doc → load_schema → generate_sql → execute_sql → [should_retry] → format_answer → END
                                                                        ↑ retry (max 3x) ↓
                                                                        └─────────────────┘
```

## Key conventions

- All MCP tools return `str` and wrap logic in `try/except`
- Logs go to `sys.stderr` — never `sys.stdout` (MCP JSON-RPC channel)
- `conn` (sqlite3) and `llm` (ChatAnthropic) are module-level globals in `agent.py`
- Dataset keys in `data_config.py` must be valid Python identifiers (used as table names)
- Use `uv` for all Python commands (`uv run`, `uv add`)
- LLM model: `claude-sonnet-4-6`

## Custom agents

Use the project agents in `.claude/agents/` for focused edits:
- `mcp-tool-editor` → changes to `server.py`
- `agent-pipeline-editor` → changes to `agent.py`
- `dataset-config-manager` → changes to `data_config.py`
