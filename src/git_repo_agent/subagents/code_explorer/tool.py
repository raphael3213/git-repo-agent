"""explore_code tool: exposes the code-explorer sub-agent to the main agent."""

from typing import Any

from langchain_core.tools import BaseTool, tool
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field


class ExploreCodeArgs(BaseModel):
    task: str = Field(
        description=(
            "One focused exploration task, written so it makes sense on its own, e.g. "
            '"Find where the profileId header is read and how it is validated" or '
            '"List every route mounted in src/app.js and which middleware each uses". '
            "The explorer can't see this conversation, so include any names or paths it needs."
        )
    )


def make_explore_code_tool(explorer: CompiledStateGraph[Any, Any, Any, Any]) -> BaseTool:
    """`explorer` is a compiled agent (see `agent.py` in this package)."""

    @tool(args_schema=ExploreCodeArgs)
    def explore_code(task: str) -> str:
        """Delegate a focused exploration task to a helper agent and get back its short report.

        The helper has the same read-only tools (search_code, grep, glob, list_dir,
        read_file) and works in its own separate context, so its raw tool output never
        fills yours: you only receive its summary, with citations.

        Use this for broad or multi-step questions that would need many searches and
        file reads, e.g. tracing a flow across files. For independent parts of a
        question, call it several times in the same turn; the calls run in parallel.
        For a single quick lookup, use the other tools directly instead.
        """
        result = explorer.invoke({"messages": [{"role": "user", "content": task}]})
        report = result["messages"][-1].text
        return report or "The explorer returned no report."

    return explore_code
