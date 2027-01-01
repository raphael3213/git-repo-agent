from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120

EXT_TO_LANG = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".mjs": Language.JS,
    ".cjs": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".go": Language.GO,
    ".java": Language.JAVA,
    ".rs": Language.RUST,
    ".md": Language.MARKDOWN,
    ".mdx": Language.MARKDOWN,
    ".html": Language.HTML,
}

_splitter_cache: dict[Language | None, RecursiveCharacterTextSplitter] = {}


def split_documents(docs: list[Document]) -> list[Document]:
    chunks: list[Document] = []
    for doc in docs:
        lang = EXT_TO_LANG.get(doc.metadata.get("extension", ""))
        text = doc.page_content

        for i, chunk in enumerate(_get_splitter(lang).split_documents([doc])):
            start = chunk.metadata["start_index"]
            end = start + len(chunk.page_content)
            chunk.metadata.update(
                {
                    "language": lang.value if lang else "text",
                    "chunk_index": i,
                    "start_line": text.count("\n", 0, start) + 1,
                    "end_line": text.count("\n", 0, end) + 1,
                }
            )
            # Header gives the embedding context about where this code lives
            chunk.page_content = f"File: {doc.metadata['source']}\n\n{chunk.page_content}"
            chunks.append(chunk)
    return chunks


# --- helpers ---
def _get_splitter(lang: Language | None) -> RecursiveCharacterTextSplitter:
    # Build each splitter once and reuse it
    if lang not in _splitter_cache:
        if lang:
            splitter = RecursiveCharacterTextSplitter.from_language(
                lang, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
            )
        _splitter_cache[lang] = splitter
    return _splitter_cache[lang]


# At ingestion:
# 1. Load and chunk the code (done ✅).
# 2. Generate a repo map with tree-sitter: files plus their key functions, classes and exports.
# 3. Generate summaries at file, folder and repo level with an LLM.
# 4. Pull out onboarding facts: README, package.json scripts, environment variables needed, entry points, tech stack.
# 5. Embed the summaries and the code chunks in the vector store, marked with metadata["level"].
