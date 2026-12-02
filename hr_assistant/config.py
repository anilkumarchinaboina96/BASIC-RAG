"""All the settings for the app live here, in one place."""

import os
from dotenv import load_dotenv
import sys

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")

## Define path of the data directory
DATA_FILE_PATH = os.path.join("data","*.txt")

##vector store path
VECTOR_STORE_PATH = os.path.join("data", "faiss_index")

#In Memory
#persistent memory - vector store path

#set llm models
LLM_MODEL_NAME = "openai/gpt-oss-20b"

EMBEDDING_MODEL_NAME = "jina-embeddings-v2-base-en"

#chunk size for text splitting
CHUNK_SIZE = 100
CHUNK_OVERLAP = 20

# maximum number of iterations for the agent
AGENT_MAX_ITERATIONS = 3

# maximum number of tokens for the LLM output
LLM_MAX_OUTPUT_TOKENS = 1024

# temperature for the LLM output
LLM_TEMPERATURE = 0.7

#RETRIVAL RESULTS
TOP_K_RESULTS = 5

SYSTEM_PROMPT = (
    "You are a helpful HR assistant. "
    "You will be provided with a question and a set of documents. "
    "Your task is to provide a concise and accurate answer to the "
    "question based on the information contained in the documents. "
    "If the answer is not present in the documents, "
    'respond with "I don\'t know".'
)

def check_api_keys():
    if not GROQ_API_KEY:
        print("Error: GROQ_API_KEY is not set. Please set it in the .env file.")
        sys.exit(1)
    if not JINA_API_KEY:
        print("Error: JINA_API_KEY is not set. Please set it in the .env file.")
        sys.exit(1)