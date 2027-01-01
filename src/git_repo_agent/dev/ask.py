"""Dev harness: chat with the agent about a repo, streaming answers.

    uv run python -m git_repo_agent.dev.ask <repo_path> "<question>"   # one-shot
    uv run python -m git_repo_agent.dev.ask <repo_path>                # interactive chat

In chat mode the conversation is remembered, so follow-ups work.
Commands: /new (fresh conversation), /quit (exit).

Not the product surface (that will be the web app); just a quick way to
exercise the agent end-to-end from the terminal.
"""

import sys
import uuid
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from git_repo_agent.agent import build_agent
from git_repo_agent.services.indexer import index_repo


def main(repo_path: str, question: str | None = None) -> None:
    repo = index_repo(repo_path, "code")  # no-op if already indexed
    agent = build_agent(repo, repo_path, checkpointer=InMemorySaver())
    thread_id = _new_thread_id()

    if question is not None:
        _ask(agent, question, thread_id)
        return

    print(f"Chatting about {repo_path}. /new = fresh conversation, /quit = exit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question == "/quit":
            break
        if question == "/new":
            thread_id = _new_thread_id()
            print("(new conversation)\n")
            continue
        _ask(agent, question, thread_id)
        print()


# --- helpers ---
def _ask(agent: CompiledStateGraph[Any, Any, Any, Any], question: str, thread_id: str) -> None:
    # Two stream modes at once:
    #   "messages" -> token-by-token chunks (for the answer text)
    #   "updates"  -> each graph step's finished output (for whole tool calls/results)
    stream = agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},
        stream_mode=["messages", "updates"],
    )
    for mode, payload in stream:
        if mode == "messages":
            _print_token(payload[0])
        elif isinstance(payload, dict):  # "updates" payloads are dicts
            _print_step(payload)
    print()


def _new_thread_id() -> str:
    return uuid.uuid4().hex


def _print_token(chunk: object) -> None:
    if isinstance(chunk, AIMessageChunk) and chunk.text:
        print(chunk.text, end="", flush=True)


def _print_step(update: dict[str, Any]) -> None:
    for step in update.values():
        for msg in (step or {}).get("messages", []):
            if isinstance(msg, AIMessage):
                for call in msg.tool_calls:
                    print(f"\n→ {call['name']}({call['args']})", flush=True)
            elif isinstance(msg, ToolMessage):
                print(f"← {msg.name}: {len(msg.content)} chars", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
