"""Owns the embedder + a cache of Chroma handles; creates/returns them per (repo, collection)."""

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings  # the ABC — depend on this, not HuggingFace


class VectorStoreProvider:
    def __init__(self, embeddings: Embeddings, base_dir: str) -> None:
        self._embeddings = embeddings  # injected (DIP) — not constructed here
        self._base_dir = Path(base_dir)
        self._store_cache: dict[str, Chroma] = {}  # (repo, collection) -> handle

    def get_store(self, repo_path: str, collection: str) -> Chroma:
        key = self._cache_key(repo_path, collection)
        if key not in self._store_cache:
            self._store_cache[key] = Chroma(
                collection_name=collection,
                embedding_function=self._embeddings,
                persist_directory=str(self._store_dir(repo_path)),
            )
        return self._store_cache[key]

    # --- helpers ---
    def _store_dir(self, repo_path: str) -> Path:
        return self._base_dir / self._repo_key(repo_path)

    @staticmethod
    def _repo_key(repo_path: str) -> str:
        abs_path = str(Path(repo_path).expanduser().resolve())
        digest = hashlib.sha1(abs_path.encode()).hexdigest()[:12]
        return f"{Path(abs_path).name}-{digest}"

    @classmethod
    def _cache_key(cls, repo_path: str, collection: str) -> str:
        return f"{cls._repo_key(repo_path)}::{collection}"
