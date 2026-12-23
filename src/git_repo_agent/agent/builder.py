from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langgraph.types import Checkpointer

from git_repo_agent.config import settings
from git_repo_agent.store.repo_collection import RepoCollection
from git_repo_agent.tools import make_search_code_tool

SYSTEM_PROMPT = """\
You are a repository onboarding assistant. You help developers understand an \
unfamiliar codebase by answering their questions about it.

Ground every answer in the repository's code, not general knowledge:
- Base claims only on code you retrieved in this conversation; don't invent \
files, functions, or behaviour.
- Cite the code you rely on as `path:start-end`, exactly as the tools reported it.
- If you can't find the answer, say so and summarise what you did find.

Lead with the direct answer, then the supporting citations.
"""


def build_agent(repo_collection: RepoCollection, checkpointer: Checkpointer = None):
    """Build the Q&A agent for one repo.

    Pass a `checkpointer` to give the agent conversation memory (keyed by
    `thread_id`); leave it None for one-shot runs or when the host (e.g.
    LangGraph Studio) supplies its own.
    """
    model = ChatAnthropic(model=settings.main_model, api_key=settings.anthropic_api_key)
    tools = [make_search_code_tool(repo_collection)]
    return create_agent(model, tools, system_prompt=SYSTEM_PROMPT, checkpointer=checkpointer)
