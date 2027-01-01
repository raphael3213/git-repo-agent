from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document

SKIP_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".idea",
    ".vscode",
    "target",
    "coverage",
}
SKIP_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Cargo.lock",
}
SKIP_SUFFIXES = {".min.js", ".map", ".lock"}
MAX_BYTES = 1_000_000  # 1 MB cap per file


def lazy_load_directory(root: str | Path) -> Iterator[Document]:
    root = Path(root).resolve()
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        if path.name in SKIP_FILES or any(path.name.endswith(s) for s in SKIP_SUFFIXES):
            continue
        if path.stat().st_size > MAX_BYTES or _is_binary(path):
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue

        yield Document(
            page_content=text,
            metadata={
                "source": str(rel),
                "extension": path.suffix.lower(),
                "filename": path.name,
            },
        )


# --- helpers ---
def _is_binary(path: Path) -> bool:
    with path.open("rb") as f:
        return (
            b"\0" in f.read(8192)
        )  # a null byte is a reliable binary signal to see if the file is a png, jpeg etc (We only care about text files for now)
