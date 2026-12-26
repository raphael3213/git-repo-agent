"""list_dir tool: show a directory's entries, LLM-facing."""

from pathlib import Path

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from git_repo_agent.services.ingest.loader import SKIP_DIRS
from git_repo_agent.tools.repo_fs._paths import RepoPathError, resolve_in_repo, to_rel

MAX_LIST_ENTRIES = 500


class ListDirArgs(BaseModel):
    path: str = Field(
        default=".",
        description="Repo-relative directory, e.g. 'src/routes'. Default: repo root.",
    )


def make_list_dir_tool(root: Path) -> BaseTool:
    @tool(args_schema=ListDirArgs)
    def list_dir(path: str = ".") -> str:
        """List the entries of a directory in the repository (folders end with '/').

        Use this to explore the project structure. Dependency/build folders
        (node_modules, .git, dist, ...) and symlinks are hidden.
        """
        target = resolve_in_repo(root, path)
        if not target.is_dir():
            raise RepoPathError(f"Not a directory: {path!r}.")

        entries = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
            if child.is_symlink() or child.name in SKIP_DIRS:
                continue
            entries.append(child.name + "/" if child.is_dir() else child.name)

        if not entries:
            return f"{to_rel(root, target)}: (empty)"
        shown = entries[:MAX_LIST_ENTRIES]
        out = f"{to_rel(root, target)}:\n" + "\n".join(shown)
        if len(entries) > len(shown):
            out += f"\n... {len(entries) - len(shown)} more entries not shown."
        return out

    list_dir.handle_tool_error = True  # RepoPathError -> message back to the model
    return list_dir
