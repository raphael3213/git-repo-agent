"""Read-only filesystem tools over the local repo (F4).

Read-only by construction: there are no write tools. Every path goes through
`_paths.resolve_in_repo`; directory walks never follow symlinks. Output uses
repo-relative paths so it lines up with search_code citations.
"""

from pathlib import Path

from langchain_core.tools import BaseTool

from git_repo_agent.tools.repo_fs.glob import make_glob_tool
from git_repo_agent.tools.repo_fs.grep import make_grep_tool
from git_repo_agent.tools.repo_fs.list_dir import make_list_dir_tool
from git_repo_agent.tools.repo_fs.read_file import make_read_file_tool


def make_repo_fs_tools(repo_root: str | Path) -> list[BaseTool]:
    """Build all read-only repo tools bound to one repo root."""
    root = Path(repo_root).resolve()
    return [
        make_list_dir_tool(root),
        make_read_file_tool(root),
        make_glob_tool(root),
        make_grep_tool(root),
    ]


__all__ = [
    "make_glob_tool",
    "make_grep_tool",
    "make_list_dir_tool",
    "make_read_file_tool",
    "make_repo_fs_tools",
]
