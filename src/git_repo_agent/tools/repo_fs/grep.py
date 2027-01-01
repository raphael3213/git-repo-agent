"""grep tool: exact text / regex search over file contents, LLM-facing.

Pure Python (no `rg` dependency), so it runs anywhere the app does.
"""

import re
from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from git_repo_agent.services.ingest.loader import MAX_BYTES, SKIP_FILES, SKIP_SUFFIXES
from git_repo_agent.tools.repo_fs._paths import (
    RepoPathError,
    compile_glob,
    is_binary,
    resolve_in_repo,
    to_rel,
    walk_files,
)

MAX_GREP_MATCHES = 100
MAX_LINE_CHARS = 300


class GrepArgs(BaseModel):
    pattern: str = Field(
        description="Python regular expression to search for, e.g. 'def build_agent' or 'class \\w+Error'."
    )
    path: str = Field(
        default=".", description="Repo-relative file or directory to search. Default: whole repo."
    )
    glob: str | None = Field(
        default=None, description="Only search files matching this glob, e.g. '*.py'."
    )
    ignore_case: bool = Field(default=False, description="Case-insensitive match.")


def make_grep_tool(root: Path) -> BaseTool:
    @tool(args_schema=GrepArgs)
    def grep(
        pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = False
    ) -> str:
        """Search file contents in the repository for an exact text or regex match.

        Returns `path:line: text` for each matching line. Use this for exact names
        (functions, classes, config keys, error messages) - search_code ranks by
        meaning and can miss literal identifiers.
        """
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as e:
            raise RepoPathError(f"Invalid regex {pattern!r}: {e}.") from e
        matches_glob = compile_glob(glob) if glob else None

        target = resolve_in_repo(root, path)
        files = [target] if target.is_file() else walk_files(root, target)

        hits: list[str] = []
        for file in files:
            rel = to_rel(root, file)
            if (matches_glob and not matches_glob(rel)) or _skip(file):
                continue
            with file.open(encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, start=1):
                    if regex.search(line):
                        hits.append(f"{rel}:{n}: {line.rstrip()[:MAX_LINE_CHARS]}")
                        if len(hits) >= MAX_GREP_MATCHES:
                            return "\n".join(hits) + (
                                f"\n... stopped at {MAX_GREP_MATCHES} matches; narrow the pattern, path or glob."
                            )
        return "\n".join(hits) if hits else f"No matches for {pattern!r}."

    grep.handle_tool_error = True  # RepoPathError -> message back to the model
    return grep


# --- helpers ---
def _skip(file: Path) -> bool:
    """Lockfiles, minified/map files, huge and binary files are noise for grep."""
    name = file.name
    if name in SKIP_FILES or any(name.endswith(s) for s in SKIP_SUFFIXES):
        return True
    return file.stat().st_size > MAX_BYTES or is_binary(file)
