"""Tools for interacting with the vector store and generating embeddings."""

from langchain_core.tools import tool


def create_search_tool(retriever):
    """Create a search tool using the provided retriever."""

    @tool
    def search_hr_policy(question: str) -> str:
        """Search for HR policy documents based on the provided question."""
        matching_chunks = retriever.invoke(question)
        return "\n\n".join([chunk.page_content for chunk in matching_chunks])
    return search_hr_policy