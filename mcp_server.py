import os
import re
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from tools import get_city_weather


load_dotenv(Path(__file__).with_name(".env"))

PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_BASE = PROJECT_ROOT / os.getenv("KB_FOLDER", "knowledge_base")

mcp = FastMCP(
    "Zorvex Weather and Knowledge Base",
    instructions=(
        "Use get_weather for live weather and search_knowledge_base for Zorvex "
        "company policy questions."
    ),
)


def _chunks_from_knowledge_base():
    chunks = []
    if not KNOWLEDGE_BASE.is_dir():
        return chunks

    for path in sorted(KNOWLEDGE_BASE.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for chunk_id, part in enumerate(
            (part.strip() for part in text.split("\n\n")),
        ):
            if part:
                chunks.append(
                    {
                        "source": path.name,
                        "chunk_id": chunk_id,
                        "text": part,
                    }
                )
    return chunks


def _lexical_search(query, top_k=3):
    terms = {term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 1}
    if not terms:
        return []

    results = []
    for chunk in _chunks_from_knowledge_base():
        words = set(re.findall(r"[a-z0-9]+", chunk["text"].lower()))
        score = len(terms.intersection(words)) / len(terms)
        if score > 0:
            results.append({**chunk, "score": score})

    results.sort(
        key=lambda result: (result["score"], len(result["text"])),
        reverse=True,
    )
    return results[:top_k]


@mcp.tool()
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return get_city_weather(city)


@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 3) -> str:
    """Search Zorvex company policy documents and return cited passages."""
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty.")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")

    try:
        from rag import search

        matches = search(query, top_k=top_k)
        if matches:
            return "\n\n".join(
                f"[{match['source']} #{match['chunk_id']}]\n{match['text']}"
                for match in matches
            )
    except Exception:
        pass

    matches = _lexical_search(query, top_k)
    if not matches:
        return "No matching knowledge-base passages found."
    return "\n\n".join(
        f"[{match['source']} #{match['chunk_id']}]\n{match['text']}"
        for match in matches
    )


@mcp.resource("zorvex://knowledge-base")
def knowledge_base_manifest() -> str:
    """List the available Zorvex knowledge-base documents."""
    paths = sorted(KNOWLEDGE_BASE.glob("*.txt")) if KNOWLEDGE_BASE.is_dir() else []
    if not paths:
        return "No knowledge-base documents found."
    return "\n".join(path.name for path in paths)


@mcp.resource("zorvex://knowledge-base/{name}")
def knowledge_base_document(name: str) -> str:
    """Read one text document from the Zorvex knowledge base."""
    if not re.fullmatch(r"[A-Za-z0-9_. -]+\.txt", name):
        raise ValueError("Document name must be a .txt file.")

    path = (KNOWLEDGE_BASE / name).resolve()
    if KNOWLEDGE_BASE.resolve() not in path.parents:
        raise ValueError("Invalid document path.")
    if not path.is_file():
        raise FileNotFoundError(f"Knowledge-base document not found: {name}")
    return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run(transport="stdio")
