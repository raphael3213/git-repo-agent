"""F1 entry point: load, chunk, embed and store a repo — after which it's queryable."""

from git_repo_agent.container import container
from git_repo_agent.services.ingest.chunker import split_documents
from git_repo_agent.services.ingest.loader import lazy_load_directory
from git_repo_agent.store.repo_collection import RepoCollection


def index_repo(repo_path: str, collection: str) -> RepoCollection:
    repo = RepoCollection(container.provider, repo_path, collection)
    if not repo.is_empty():
        return repo  # already indexed — skip re-embed (F1 DoD)

    docs = list(lazy_load_directory(repo_path))
    chunks = split_documents(docs)
    repo.add(chunks)
    return repo
