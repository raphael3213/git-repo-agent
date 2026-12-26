"""glob tool: find files by path pattern, LLM-facing."""

from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from git_repo_agent.tools.repo_fs._paths import compile_glob, to_rel, walk_files

MAX_GLOB_RESULTS = 200


class GlobArgs(BaseModel):
    pattern: str = Field(
        description=(
            "Glob pattern relative to the repo root. '*' matches within one folder, '**' across "
            "folders: 'src/**/*.ts', 'tests/*.py'. A pattern without '/' matches file names at "
            "any depth: '*.py'."
        )
    )


def make_glob_tool(root: Path) -> BaseTool:
    @tool(args_schema=GlobArgs)
    def glob(pattern: str) -> str:
        """Find files in the repository by path pattern (e.g. '**/*.py', 'src/routes/*').

        Use this to find files by name or extension. Returns repo-relative paths.
        """
        matches_pattern = compile_glob(pattern)
        matches = [rel for f in walk_files(root, root) if matches_pattern(rel := to_rel(root, f))]
        if not matches:
            return f"No files match {pattern!r}."
        shown = matches[:MAX_GLOB_RESULTS]
        out = "\n".join(shown)
        if len(matches) > len(shown):
            out += f"\n... {len(matches) - len(shown)} more; use a narrower pattern."
        return out

    glob.handle_tool_error = True  # RepoPathError -> message back to the model
    return glob
