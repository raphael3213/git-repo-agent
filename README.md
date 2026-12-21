# git-repo-agent

A Python **deep agent** that ingests a Git repository and helps you understand and
onboard to it — answering "where/how is X handled?", explaining flows across files,
surfacing entry points, and maintaining an `AGENTS.md` onboarding doc, with human
approval on any write.

Built on [`deepagents`](https://docs.langchain.com/oss/python/deepagents/overview) /
LangChain / LangGraph. A terminal (CLI) tool.

## Status

Scaffolding. See the PRD for features and definitions of done.

## Stack

- `deepagents`, `langchain`, `langgraph`, `langchain-anthropic`
- `pydantic-settings` (config), `typer` (CLI)
- `uv` (package manager)

## Setup

```bash
uv sync
cp .env.example .env   # add your ANTHROPIC_API_KEY
```
