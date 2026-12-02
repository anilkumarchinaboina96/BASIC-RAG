"""connect to the LLM model and generate responses based on the input query."""

from langchain_groq import ChatGroq
from hr_assistant import config


def get_llm():
    """Initialize and return the LLM model."""
    llm = ChatGroq(
        model_name=config.LLM_MODEL_NAME,
        api_key=config.GROQ_API_KEY,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_OUTPUT_TOKENS
    )
    return llm