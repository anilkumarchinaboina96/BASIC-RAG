# Basic RAG

A basic Retrieval-Augmented Generation (RAG) project for answering questions from a collection of HR policy documents.

## Project Structure

```text
.
|-- data/
|   |-- hr_policy_001_attendance.txt
|   |-- hr_policy_002_leave.txt
|   |-- hr_policy_003_code_of_conduct.txt
|   |-- hr_policy_004_recruitment.txt
|   `-- hr_policy_005_performance.txt
|-- faiss_index/          # Saved FAISS index files
|-- hr_assistant/
|   |-- agent.py          # Agent construction
|   |-- config.py         # Model, chunking, and path settings
|   |-- document_loader.py
|   |-- embeddings.py
|   |-- llm.py
|   |-- pipeline.py       # Wires the RAG components together
|   |-- splitter.py
|   |-- tools.py
|   `-- vector_store.py
|-- app.py                # Streamlit web interface
|-- main.py               # Command-line demo entry point
|-- requirements.txt
`-- README.md
```

## How It Works

The RAG workflow loads the HR policy text files, splits them into searchable chunks, creates embeddings, stores those embeddings in FAISS, retrieves relevant policy sections for a question, and sends the retrieved context to a language model to generate an answer.

## Prerequisites

- Python 3.12 (recommended for package compatibility)
- A Groq API key for the `openai/gpt-oss-20b` chat model
- A Jina API key for the `jina-embedding-v2-base-en` embedding model

## Setup

1. Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell reports that script execution is disabled, allow scripts for the
current terminal session and retry activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

2. Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

   Upgrade `pip` first if packages fail to install:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_api_key_here
JINA_API_KEY=your_jina_api_key_here
```

4. Run the command-line application:

```powershell
python main.py
```

LangChain calls are traced automatically when `LANGSMITH_TRACING=true`; the
CLI waits for queued traces before exiting. If a LangSmith request returns
`401 Invalid token`, replace `LANGSMITH_API_KEY` with a valid key for the
configured endpoint and workspace.

5. Run the Streamlit web interface:

```powershell
python -m streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## LangSmith Tracing

Add these settings to the project’s `.env` to trace agent runs from both
`main.py` and Streamlit:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_AGENT_ID=rag-agent
LANGSMITH_AGENT_ENVIRONMENT=local
LANGSMITH_API_KEY=your_langsmith_api_key_here
```

Use a valid LangSmith API key for the same workspace and region as the endpoint.
`LANGSMITH_AGENT_ID` must be the stable ID of an agent registered in that
workspace, and the agent must have a `local` environment. Do not also set
`LANGSMITH_PROJECT`, `LANGCHAIN_PROJECT`, or `LANGCHAIN_SESSION` when using
agent addressing.

Run the policy evaluation with:

```powershell
python evaluate.py
```

The evaluation creates or reuses the `hr_assistant_evaluation` LangSmith
dataset, then sends each assistant answer and its retrieved context to the
configured Groq model for correctness and groundedness scoring. It requires
`GROQ_API_KEY`, `JINA_API_KEY`, and `LANGSMITH_API_KEY` in the project `.env`.

## Running the Application

`main.py` builds the HR assistant, processes the text files in `data/`,
splits them into chunks, creates Jina embeddings, stores or retrieves the
FAISS vector index, and uses a Groq chat model to answer the demo questions.

The FAISS index is stored in `faiss_index/`. Rebuild it when policy
documents are added or changed.

Example questions:

- What are the standard working hours?
- How many paid rest breaks are employees entitled to?
- What leave types are available?
- What conduct rules apply to employees?

## Dependencies

- `langchain`, `langchain-core`, and `langchain-community`
- `langchain-groq` for Groq chat models
- `langchain-text-splitters` for document chunking
- `faiss-cpu` for vector search
- `python-dotenv` for environment variables
- `streamlit` for web-interface development

## Notes

- Keep both API keys in `.env`; never commit credentials.
- Use text policy documents under `data/` for the current loader.
- The default data pattern is `data/*.txt`.
- Run commands from the project root so relative paths resolve correctly.
