import sys

from kaggle_data_mcp import agent


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: uv run python main.py <your question>")
        print('Example: uv run python main.py "What is the average age of online shoppers?"')
        sys.exit(0)

    user_query = " ".join(sys.argv[1:])
    print(f"Question: {user_query}\n")

    result = agent.run_query(user_query)

    print("\n--- Generated SQL ---")
    print(result.get("sql_query") or "(none)")
    print("\n--- Results ---")
    print(result.get("results") or "(no results)")
    print("\n--- Final Answer ---")
    print(result.get("final_answer") or "(none)")

    if agent.conn:
        agent.conn.close()


if __name__ == "__main__":
    main()
