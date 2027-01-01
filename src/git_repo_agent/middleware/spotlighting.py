"""`SpotlightingMiddleware`: F4.5 hardening B.

Spotlighting (Microsoft Research, 2024) is a prompt-injection defence: mark
untrusted content with clear delimiters so the model can tell data apart from
instructions. This is the "delimiting" variant.

Every tool result is wrapped in a `<tool_output ... trust="untrusted">` block
before the model sees it, so the model can tell repository data apart from its
real instructions. Any tags inside the content that could fake that boundary
(`</tool_output>`, `<system>`, ...) are neutralised first, so a file can't
close the wrapper early and pretend to be the operator.

This is presentation and policy, not a security boundary: the real limits
(read-only tools, path checks) live in the tools themselves.
"""

import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

# Opening or closing tags that could pass for a message or wrapper boundary,
# e.g. `</tool_output>`, `<system>`, `< /assistant`, `<user role=...>`.
_FORGED_TAG = re.compile(
    r"<(\s*/?\s*)(tool_output|system|assistant|user|human|instructions?)\b",
    re.IGNORECASE,
)


def neutralize(text: str) -> str:
    """Defang boundary-looking tags: `</system>` becomes `&lt;/system>`."""
    return _FORGED_TAG.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}", text)


def wrap(tool_name: str, content: str) -> str:
    return (
        f'<tool_output tool="{tool_name}" trust="untrusted">\n{neutralize(content)}\n</tool_output>'
    )


class SpotlightingMiddleware(AgentMiddleware):
    """Spotlight tool results: wrap each one in an untrusted-data block.

    `tools` is a whitelist: only results from these tool names are wrapped.
    Results from any other tool pass through raw (not wrapped, not neutralised),
    so add every tool that returns untrusted content to the list.
    """

    def __init__(self, tools: frozenset[str] | set[str]) -> None:
        super().__init__()
        # Not `self.tools`: AgentMiddleware uses that name for tools a middleware
        # adds to the agent, so create_agent would try to register these strings.
        self._tool_names = frozenset(tools)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return self._mark(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        return self._mark(request, await handler(request))

    def _mark(
        self, request: ToolCallRequest, result: ToolMessage | Command[Any]
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        if call["name"] not in self._tool_names:
            return result
        # Commands (state updates) and non-text content pass through untouched.
        if not isinstance(result, ToolMessage) or not isinstance(result.content, str):
            return result
        marked = wrap(call["name"], result.content)
        return result.model_copy(update={"content": marked})
