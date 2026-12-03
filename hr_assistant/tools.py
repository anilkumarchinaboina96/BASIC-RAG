"""Tools for interacting with the vector store and generating embeddings."""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.tools import tool


def create_search_tool(
    retriever,
    on_retrieval: Callable[[list[Document]], None] | None = None,
):
    """Create a search tool using the provided retriever."""

    @tool
    def search_hr_policy(question: str) -> str:
        """Search for HR policy documents based on the provided question."""
        matching_chunks = retriever.invoke(question)
        if on_retrieval is not None:
            on_retrieval(matching_chunks)
        return "\n\n".join([chunk.page_content for chunk in matching_chunks])

    return search_hr_policy