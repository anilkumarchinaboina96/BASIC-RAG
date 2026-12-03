"""store chunk embeddings in  FAISS so we can retrieve them later for question answering"""

import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import JinaEmbeddings
from hr_assistant import config
from hr_assistant.splitter import split_text_into_chunks

#build the vector store
def build_vector_store(documents):
    """Build a FAISS vector store from the given documents."""
    # Split the documents into chunks
    text_chunks = split_text_into_chunks(documents)

    embedding_model = JinaEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        jina_api_key=config.JINA_API_KEY,
    )
    vector_store = FAISS.from_documents(text_chunks, embedding_model)

    # Save the vector store to disk
    os.makedirs(config.VECTOR_STORE_PATH, exist_ok=True)
    vector_store.save_local(config.VECTOR_STORE_PATH)

    return vector_store

#load the vector store
def load_vector_store():
    """Load the FAISS vector store from disk."""
    if os.path.exists(config.VECTOR_STORE_PATH):
        embedding_model = JinaEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            jina_api_key=config.JINA_API_KEY,
        )
        vector_store = FAISS.load_local(
            config.VECTOR_STORE_PATH,
            embedding_model,
            allow_dangerous_deserialization=True,
        )
        return vector_store
    else:
        raise FileNotFoundError(f"Vector store not found at {config.VECTOR_STORE_PATH}. Please build it first.")

#check if the vector store exists
def vector_store_exists():
    """Check if the FAISS vector store exists on disk."""
    required_files = ("index.faiss", "index.pkl")
    store_exists = os.path.isdir(config.VECTOR_STORE_PATH) and all(
        os.path.isfile(os.path.join(config.VECTOR_STORE_PATH, file_name))
        for file_name in required_files
    )

    if not store_exists:
        print(f"Vector store not found at {config.VECTOR_STORE_PATH}. Please build it first.")

    return store_exists

#get the retriever from the vector store
def get_retriever(vector_store):
    """Turn a vector store into a retriever and get retrieve results."""
    retriever = vector_store.as_retriever(search_kwargs={"k": config.TOP_K_RESULTS})
    return retriever
