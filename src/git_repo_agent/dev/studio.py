"""Entry point for LangGraph Studio (`langgraph dev`, see langgraph.json).

Studio loads a module-level `graph` with no arguments, so the repo to chat
about comes from the REPO_PATH environment variable instead of the CLI.
No checkpointer here: the Studio server supplies its own.

    REPO_PATH=/path/to/repo uv run langgraph dev
"""

import os

from git_repo_agent.agent import build_agent
from git_repo_agent.services.indexer import index_repo

REPO_PATH = os.environ.get("REPO_PATH", "src/git_repo_agent")

graph = build_agent(index_repo(REPO_PATH, "code"), REPO_PATH)
