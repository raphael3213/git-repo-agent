"""Composition root — the ONE place that wires concrete implementations."""

from dataclasses import dataclass

from langchain_huggingface import HuggingFaceEmbeddings

from git_repo_agent.config import settings
from git_repo_agent.store.provider import VectorStoreProvider

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass
class Container:
    provider: VectorStoreProvider


def build_container() -> Container:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    provider = VectorStoreProvider(embeddings=embeddings, base_dir=settings.vector_store_dir)
    return Container(provider=provider)


container = build_container()  # the single app-wide instance
