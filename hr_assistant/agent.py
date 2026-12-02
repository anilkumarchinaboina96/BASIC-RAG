"""Build a conversational agent that ties the llm and the search tool together."""

from langchain.agents import create_agent
from hr_assistant import config

# Create the agent with the specified LLM and search tool
def build_agent(llm, tools):
    """Build and return a conversational agent using the provided LLM and search tool."""
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=config.SYSTEM_PROMPT,
        debug=False,
    )
    return agent