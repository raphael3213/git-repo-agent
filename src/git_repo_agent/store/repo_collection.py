"""Per-repo domain operations over one collection: query + write."""

from langchain_core.documents import Document

from git_repo_agent.store.provider import VectorStoreProvider


class RepoCollection:
    def __init__(self, provider: VectorStoreProvider, repo_path: str, collection: str) -> None:
        self._provider = provider
        self._repo_path = repo_path
        self._collection = collection

    def add(self, chunks: list[Document]) -> list[str]:
        """Embed + store chunks in this repo's collection."""
        return self._store.add_documents(chunks)

    def query(self, text: str, k: int = 5) -> list[Document]:
        """Return the k most relevant chunks for a natural-language query."""
        return self._store.similarity_search(text, k=k)

    def is_empty(self) -> bool:
        """True if nothing has been indexed yet (used to skip re-embedding)."""
        return self._store._collection.count() == 0

    @property
    def _store(self):
        # one cached Chroma handle, resolved via the provider
        return self._provider.get_store(self._repo_path, self._collection)
