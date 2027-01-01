"""search_code tool: semantic search over a repo's code, LLM-facing."""

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from git_repo_agent.store.repo_collection import RepoCollection


class SearchCodeArgs(BaseModel):
    query: str = Field(
        description=(
            "Natural-language description of the code to find, e.g. "
            '"where is authentication handled" or "function that parses config". '
            "Prefer a descriptive phrase over a single keyword."
        )
    )
    k: int = Field(
        default=5,
        ge=1,
        le=20,
        description=(
            "Maximum number of code chunks to return (1-20, default 5). "
            "Increase for broad exploration, decrease for a focused lookup."
        ),
    )


def make_search_code_tool(repo_collection: RepoCollection) -> BaseTool:
    @tool(args_schema=SearchCodeArgs)
    def search_code(query: str, k: int = 5) -> str:
        """Semantically search the repository's code and return the most relevant snippets.

        Performs meaning-based (vector) search - NOT exact text or grep - over the indexed
        code. Returns up to `k` code chunks (default 5), each prefixed with its file path
        and line range, ordered by relevance.

        Use this to locate where or how something is implemented when you don't know the
        exact file or symbol. Do NOT use it for exact-string matches, listing files, or
        reading a whole file - it ranks by meaning, so literal identifiers may not surface.
        If results look off-target, search again with different wording; several searches
        are fine. Returns "No relevant code found." when nothing is relevant.
        """
        hits = repo_collection.query(query, k=k)
        if not hits:
            return "No relevant code found."
        return "\n\n".join(_format_hit(hit) for hit in hits)

    return search_code


# --- helpers ---
def _format_hit(doc: Document) -> str:
    meta = doc.metadata
    location = (
        f"{meta.get('source', '?')}:{meta.get('start_line', '?')}-{meta.get('end_line', '?')}"
    )
    return f"{location}\n{doc.page_content}"
