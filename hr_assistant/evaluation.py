""" Evaluation functions for the HR assistant. """

from langsmith.run_helpers import LOGGER

from langchain_openai import ChatOpenAI
from langsmith import LangSmithTracer, Client
from hr_assistant import config
from hr_assistant.gateway import PRIMARY_PROVIDER
from hr_assistant.pipeline import build_hr_assistant, ask
from hr_assistant.logger import get_logger
from hr_assistant.vector_store import get_vector_store, load_vector_store

from openeval.llm import create_llm_as_judge
from openevals.prompts import correctness_prompt, helpfulness_prompt, harmlessness_prompt,RAG_GROUNDEDNESS_PROMPT, RAG_FAIRNESS_PROMPT, RAG_RELEVANCE_PROMPT, RAG_SAFETY_PROMPT


LOGGER = get_logger(__name__)

DATASET_NAME = "hr_assistant_evaluation"

TEST_CASES = [
    {
        "question": "What is the company's policy on remote work?",
        "expected_answer": "The company's policy allows employees to work remotely up to two days per week, with manager approval.",
    },
    {
        "question": "How many vacation days do employees get per year?",
        "expected_answer": "Employees are entitled to 15 vacation days per year.",
    },
    {
        "question": "What is the procedure for reporting harassment in the workplace?",
        "expected_answer": "Employees should report harassment to their HR representative or use the anonymous reporting hotline.",
    },
    {
        "question": "What is the company's policy on maternity leave?",
        "expected_answer": "The company provides 12 weeks of paid maternity leave for eligible employees.",
    },
    {
        "question": "How does the company handle performance reviews?",
        "expected_answer": "Performance reviews are conducted annually, with feedback provided by managers and peers.",
    },
]


JUDEGE_MODEL_NAME = "gpt-4o"

#MAKING A JUDEGE LLM

judge_llm = create_llm_as_judge(model_name=JUDEGE_MODEL_NAME)

def _get_judge_llm():
    """Get the judge LLM."""
    headers = createHeaders(api_key=config.PORTKEY_API_KEY)
    return ChatOpenAI(
        api_key = 'portkey',
        base_url = PORTERKEY_GATEWAY_URL,
        model = LLM_MODEL_NAME,
        default_headers = headers,
    )

def _ensure_dataset(client: Client):
    """Create the langsmith dataset if it doesn't exist  """
    if client.has_dataset(dataset_name=DATASET_NAME ):
        LOGGER.info("Dataset '%s' already exists, resuing it", DATASET_NAME,len(TEST_CASES))
        return client.read_dataset(dataset_name=DATASET_NAME)

    LOGGER.info("Create data set '%s' with %d example(s)", DATASET_NAME)
    dataset = client.create_dataset(dataset_name=DATASET_NAME)
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {"inputs":{"question": case["question"]},"outputs":{"answer": case["answer"]}}
            for case in TEST_CASES
        ]

    )
    return dataset

def run_evaluation():
    """Upload the dataset (if needed) """
    Client = Client()
    dataset = _ensure_dataset(Client)

    agnet = build_hr_assistant()
    retriever = get_retriever(load_vector_store())

    def target(input:dict) -> dict:
        """ Run one test question through the real agent """
        answer = ask(agent, input[question])
        chunks = retriever.invoke(inputs["question"])
        context = "\n\n".join(chunk.page_content for chunk in chunks)
        return {"answer":answer, "context":context}

    correctness_evaluator = create_llm_as_judge(
        prompt = correctness_prompt,
        feedback_key = "correctness",
        
    )
