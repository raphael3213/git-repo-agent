from pathlib import Path

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langgraph.types import Checkpointer

from git_repo_agent.config import settings
from git_repo_agent.store.repo_collection import RepoCollection
from git_repo_agent.tools import make_repo_fs_tools, make_search_code_tool

SYSTEM_PROMPT = """\
You are a repository onboarding assistant. You help developers understand an \
unfamiliar codebase by answering their questions about it.

Ground every answer in the repository's code, not general knowledge:
- Base claims only on code you retrieved in this conversation; don't invent \
files, functions, or behaviour.
- Cite the code you rely on as `path:start-end`, exactly as the tools reported it.
- If you can't find the answer, say so and summarise what you did find.

Finding code:
- `search_code` finds code by meaning when you don't know where it lives.
- `grep` and `glob` find exact names and files; `list_dir` shows structure.
- Before citing a snippet from `search_code`, confirm it with `read_file`.

Lead with the direct answer, then the supporting citations.
"""


def build_agent(
    repo_collection: RepoCollection,
    repo_root: str | Path,
    checkpointer: Checkpointer = None,
):
    """Build the Q&A agent for one repo.

    `repo_collection` is the repo's vector index (for search_code); `repo_root`
    is its checkout on disk (for the read-only file tools).

    Pass a `checkpointer` to give the agent conversation memory (keyed by
    `thread_id`); leave it None for one-shot runs or when the host (e.g.
    LangGraph Studio) supplies its own.
    """
    model = ChatAnthropic(model=settings.main_model, api_key=settings.anthropic_api_key)
    tools = [make_search_code_tool(repo_collection), *make_repo_fs_tools(repo_root)]
    return create_agent(model, tools, system_prompt=SYSTEM_PROMPT, checkpointer=checkpointer)
