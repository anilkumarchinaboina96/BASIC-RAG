"""Create a LangSmith dataset and evaluate the HR assistant with a Groq judge."""

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langsmith import Client
from langsmith.schemas import Example, Run
from pydantic import BaseModel, Field

from hr_assistant import config
from hr_assistant.pipeline import ask_hr_assistant, build_hr_assistant
from hr_assistant.vector_store import get_retriever, load_vector_store

LOGGER = logging.getLogger(__name__)

DATASET_NAME = "hr_assistant_evaluation"

TEST_CASES = [
    {
        "question": "What are the expectations for employees approved to work remotely?",
        "expected_answer": "They must remain reachable during core hours and attend required meetings. Remote work does not change leave, overtime, or attendance obligations.",
    },
    {
        "question": "How many days of annual leave do full-time employees receive?",
        "expected_answer": "Full-time employees receive 20 days of paid annual leave per calendar year, accrued monthly. Up to five unused days may be carried forward with manager approval.",
    },
    {
        "question": "How can employees report suspected misconduct?",
        "expected_answer": "Employees may report suspected misconduct to their manager, Human Resources, or the confidential ethics hotline. Retaliation against good-faith reporters is prohibited.",
    },
    {
        "question": "How much paid parental leave do primary and secondary caregivers receive?",
        "expected_answer": "Primary caregivers receive 16 weeks of paid parental leave, and secondary caregivers receive four weeks. Leave generally must be used within 12 months of the birth or adoption.",
    },
    {
        "question": "When do formal performance reviews take place?",
        "expected_answer": "Formal reviews take place twice per year: a mid-year check-in in July and an annual review in December.",
    },
]

JUDGE_MODEL_NAME = config.LLM_MODEL_NAME

def _get_judge_llm():
    """Create the judge using the same Groq credentials and model as the app."""
    config.check_api_keys()
    return ChatGroq(
        model=JUDGE_MODEL_NAME,
        api_key=config.GROQ_API_KEY,
        temperature=0,
    )


class JudgeResult(BaseModel):
    score: int = Field(
        ge=0,
        le=100,
        description="A percentage score from 0 (not met) to 100 (fully met).",
    )
    reasoning: str = Field(description="Brief explanation for the score.")


def _ensure_dataset(client: Client):
    """Create the LangSmith dataset if it does not exist."""
    if client.has_dataset(dataset_name=DATASET_NAME):
        LOGGER.info("Dataset '%s' already exists; reusing it", DATASET_NAME)
        return client.read_dataset(dataset_name=DATASET_NAME)

    LOGGER.info("Creating dataset '%s' with %d examples", DATASET_NAME, len(TEST_CASES))
    dataset = client.create_dataset(dataset_name=DATASET_NAME)
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": {"question": case["question"]},
                "outputs": {"answer": case["expected_answer"]},
            }
            for case in TEST_CASES
        ],
    )
    return dataset


def _required_text(values: dict[str, Any] | None, key: str, source: str) -> str:
    value = values.get(key) if values is not None else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source} must contain a non-empty '{key}' value")
    return value


def run_evaluation():
    """Run correctness and groundedness evaluations and return LangSmith results."""
    client = Client()
    dataset = _ensure_dataset(client)

    agent = build_hr_assistant()
    retriever = get_retriever(load_vector_store())
    judge = _get_judge_llm().with_structured_output(JudgeResult)

    def target(inputs: dict[str, Any]) -> dict[str, str]:
        """Run one test question through the assistant and retrieve its context."""
        question = _required_text(inputs, "question", "Evaluation inputs")
        answer = ask_hr_assistant(agent, question)
        chunks = retriever.invoke(question)
        context = "\n\n".join(chunk.page_content for chunk in chunks)
        return {"answer": answer, "context": context}

    def correctness_evaluator(run: Run, example: Example) -> dict[str, Any]:
        """Score whether the answer correctly addresses the reference answer."""
        inputs = example.inputs or {}
        outputs = run.outputs or {}
        question = _required_text(inputs, "question", "Dataset inputs")
        expected_answer = _required_text(example.outputs, "answer", "Dataset outputs")
        answer = _required_text(outputs, "answer", "Assistant outputs")
        result = judge.invoke(
            [
                SystemMessage(
                    content=(
                        "Evaluate whether the assistant answer is factually correct "
                        "and sufficiently answers the question, using the reference "
                        "answer as the expected facts. Return an integer percentage "
                        "from 0 to 100: 100 means all key facts are correct and the "
                        "question is fully answered; 0 means the answer is irrelevant "
                        "or wholly incorrect. Give partial credit in proportion to "
                        "the correct requested facts, and penalize contradictions."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Question: {question}\n"
                        f"Reference answer: {expected_answer}\n"
                        f"Assistant answer: {answer}"
                    )
                ),
            ]
        )
        print(
            f"[correctness] {question}\n"
            f"Score: {result.score}% | {result.reasoning}",
            flush=True,
        )
        return {
            "key": "correctness",
            "score": result.score,
            "comment": result.reasoning,
        }

    def groundedness_evaluator(run: Run, example: Example) -> dict[str, Any]:
        """Score whether the answer is supported by retrieved policy context."""
        inputs = example.inputs or {}
        outputs = run.outputs or {}
        question = _required_text(inputs, "question", "Dataset inputs")
        answer = _required_text(outputs, "answer", "Assistant outputs")
        context = outputs.get("context")
        if not isinstance(context, str):
            raise ValueError("Assistant outputs must contain a 'context' string")
        result = judge.invoke(
            [
                SystemMessage(
                    content=(
                        "Evaluate whether every factual claim in the assistant answer "
                        "is supported by the supplied policy context. An answer that "
                        "states it does not know is grounded when the context lacks "
                        "the requested information. Return an integer percentage "
                        "from 0 to 100: 100 means all factual claims are supported "
                        "and 0 means none are supported or the answer contradicts "
                        "the context. Give partial credit in proportion to the "
                        "supported claims."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Question: {question}\n"
                        f"Retrieved policy context:\n{context}\n"
                        f"Assistant answer: {answer}"
                    )
                ),
            ]
        )
        print(
            f"[groundedness] {question}\n"
            f"Score: {result.score}% | {result.reasoning}",
            flush=True,
        )
        return {
            "key": "groundedness",
            "score": result.score,
            "comment": result.reasoning,
        }

    LOGGER.info("Running evaluation against dataset '%s'", DATASET_NAME)
    return client.evaluate(
        target,
        data=dataset,
        evaluators=[correctness_evaluator, groundedness_evaluator],
        experiment_prefix="hr-policy-eval",
        description="HR policy assistant correctness and groundedness evaluation",
    )
