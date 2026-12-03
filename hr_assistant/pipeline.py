"""wire all the components together to create a pipeline for the RAG system"""

from collections.abc import Callable

from langchain_core.documents import Document
from langsmith import traceable

from hr_assistant import config
from hr_assistant.agent import build_agent
from hr_assistant.document_loader import load_documents
from hr_assistant.llm import get_llm
from hr_assistant.splitter import split_text_into_chunks
from hr_assistant.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
    vector_store_exists,
)
from hr_assistant.tools import create_search_tool


def build_vector_store_for_documents(documents):
    """Build a vector store for the given documents."""
    if vector_store_exists():
        print("Vector store already exists. Loading existing vector store.")
        vector_store = load_vector_store()
        return vector_store

    print("Vector store does not exist. Building a new vector store.")
    return build_vector_store(documents)


@traceable(
    name="build_hr_assistant",
    run_type="chain",
    tags=["hr-assistant"],
    process_inputs=lambda inputs: {
        "file_path": inputs.get("file_path", config.DATA_FILE_PATH)
    },
    process_outputs=lambda _: {"status": "ready"},
)
def build_hr_assistant(
    file_path: str = config.DATA_FILE_PATH,
    *,
    on_retrieval: Callable[[list[Document]], None] | None = None,
):
    """Build the HR assistant pipeline."""
    # Ensure API keys are set
    config.check_api_keys()

    llm = get_llm()
    # Load documents
    documents = load_documents(file_path=file_path)

    # Build vector store
    vector_store = build_vector_store_for_documents(documents)

    # Get retriever from vector store
    retriever = get_retriever(vector_store)

    # Create search tool
    search_tool = create_search_tool(retriever, on_retrieval=on_retrieval)

    # Build the agent
    agent = build_agent(llm, tools=[search_tool])

    return agent


# asking the agent a question and getting the plain answer
@traceable(
    name="ask_hr_assistant",
    run_type="chain",
    tags=["hr-assistant"],
    process_inputs=lambda inputs: {"question": inputs["question"]},
)
def ask_hr_assistant(agent, question: str) -> str:
    """Ask the HR assistant a question and get the answer."""
    response = agent.invoke({
        "messages": [{"role": "user", "content": question}]
    })
    return response["messages"][-1].content
