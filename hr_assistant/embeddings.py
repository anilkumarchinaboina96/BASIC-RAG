"""Generate embeddings for the text chunks using Jina Embeddings"""

from langchain_community.embeddings import JinaEmbeddings
from hr_assistant import config

def generate_embeddings(text_chunks):
    """Generate embeddings for the given text chunks using Jina Embeddings."""
    embedding_model = JinaEmbeddings(model_name=config.EMBEDDING_MODEL_NAME, api_key=config.JINA_API_KEY)
    embeddings = embedding_model.embed_documents(text_chunks)
    return embeddings