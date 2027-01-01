"""Path guard + safe directory walking shared by the read-only repo tools.

Security boundary for F4: every path the LLM gives a tool goes through
`resolve_in_repo` before anything touches the disk. It rejects:
  - absolute paths            ("/etc/passwd" - pathlib would drop the root)
  - escapes via ".."          ("../../.env")
  - any symlink on the path   ("docs/etc/hosts" where docs -> /)
and double-checks the fully resolved result is still inside the repo.

`walk_files` never follows symlinks, so glob/grep can't wander out either.
`compile_glob` turns a glob into a matcher over repo-relative paths.
"""

import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from langchain_core.tools import ToolException

from git_repo_agent.services.ingest.loader import SKIP_DIRS


class RepoPathError(ToolException):
    """A path was rejected. Subclasses ToolException so the tool returns the
    message to the model (with handle_tool_error=True) instead of crashing the run."""


def resolve_in_repo(root: Path, path: str) -> Path:
    """Map an LLM-supplied repo-relative path to a real path inside `root`, or raise."""
    root = root.resolve()
    raw = Path(path or ".")

    if raw.is_absolute():
        raise RepoPathError(
            f"Absolute paths are not allowed: {path!r}. Use a repo-relative path like 'src/app.py'."
        )

    # Collapse "a/../b" lexically first, so ".." can't be hidden mid-path.
    normalized = Path(os.path.normpath(raw))
    if normalized.parts and normalized.parts[0] == "..":
        raise RepoPathError(f"Path escapes the repository: {path!r}.")

    # Refuse to go through any symlink, even one that points back inside the repo.
    current = root
    for part in normalized.parts:
        if part == ".":
            continue
        current = current / part
        if current.is_symlink():
            raise RepoPathError(f"Symlinks are not followed: {to_rel(root, current)!r}.")

    # Defence in depth: whatever happened above, the real location must be inside root.
    target = (root / normalized).resolve()
    if not target.is_relative_to(root):
        raise RepoPathError(f"Path escapes the repository: {path!r}.")
    return target


def to_rel(root: Path, path: Path) -> str:
    """Repo-relative POSIX path for output (matches search_code citations)."""
    rel = path.relative_to(root.resolve()).as_posix()
    return rel or "."


def walk_files(root: Path, start: Path) -> Iterator[Path]:
    """Yield regular files under `start`, sorted, skipping SKIP_DIRS and all symlinks."""
    for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
        here = Path(dirpath)
        # Prune in place: os.walk won't descend into removed dirs.
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not (here / d).is_symlink()
        )
        for name in sorted(filenames):
            file = here / name
            if not file.is_symlink() and file.is_file():
                yield file


def is_binary(path: Path) -> bool:
    with path.open("rb") as f:
        return b"\0" in f.read(8192)


def compile_glob(pattern: str) -> Callable[[str], bool]:
    """Glob -> matcher over repo-relative POSIX paths. '**' spans folders, '*' doesn't.

    A pattern without '/' matches file names at any depth ('*.py' == '**/*.py').
    """
    if pattern.startswith("/") or ".." in Path(pattern).parts:
        raise RepoPathError(f"Glob must be repo-relative without '..': {pattern!r}.")
    if "/" not in pattern:
        pattern = "**/" + pattern

    regex, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex, i = regex + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            regex, i = regex + ".*", i + 2
        elif pattern[i] == "*":
            regex, i = regex + "[^/]*", i + 1
        elif pattern[i] == "?":
            regex, i = regex + "[^/]", i + 1
        else:
            regex, i = regex + re.escape(pattern[i]), i + 1
    compiled = re.compile(regex + r"\Z")
    return lambda rel: compiled.match(rel) is not None
