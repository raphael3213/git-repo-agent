"""read_file tool: read a file (or a line range) with line numbers, LLM-facing."""

from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from git_repo_agent.services.ingest.loader import MAX_BYTES
from git_repo_agent.tools.repo_fs._paths import RepoPathError, is_binary, resolve_in_repo, to_rel

MAX_READ_LINES = 400
MAX_READ_BYTES = MAX_BYTES * 5  # paging makes big files fine; this just stops absurd ones


class ReadFileArgs(BaseModel):
    path: str = Field(description="Repo-relative file path, e.g. 'src/app.js'.")
    start_line: int = Field(default=1, ge=1, description="First line to read (1-based, inclusive).")
    end_line: int | None = Field(
        default=None,
        ge=1,
        description=f"Last line to read (inclusive). Default: start_line + {MAX_READ_LINES - 1}.",
    )


def make_read_file_tool(root: Path) -> BaseTool:
    @tool(args_schema=ReadFileArgs)
    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a file from the repository, with line numbers.

        Returns at most 400 lines per call; for longer files, call again with a
        later start_line. Use this to confirm code before citing it - snippets
        from search_code may be partial. Cite as `path:start-end` using these numbers.
        """
        target = resolve_in_repo(root, path)
        if not target.is_file():
            raise RepoPathError(f"Not a file: {path!r}. Use list_dir or glob to find files.")
        if target.stat().st_size > MAX_READ_BYTES or is_binary(target):
            raise RepoPathError(f"{path!r} is binary or too large to read.")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"{to_rel(root, target)}: (empty file)"
        if start_line > total:
            raise RepoPathError(
                f"start_line {start_line} is past the end of {path!r} ({total} lines)."
            )

        last = min(end_line or total, start_line + MAX_READ_LINES - 1, total)
        if last < start_line:
            raise RepoPathError("end_line must be >= start_line.")

        width = len(str(last))
        body = "\n".join(f"{n:>{width}}| {lines[n - 1]}" for n in range(start_line, last + 1))
        header = f"{to_rel(root, target)}:{start_line}-{last} (of {total} lines)"
        footer = f"\n... more below; continue with start_line={last + 1}." if last < total else ""
        return f"{header}\n{body}{footer}"

    read_file.handle_tool_error = True  # RepoPathError -> message back to the model
    return read_file
