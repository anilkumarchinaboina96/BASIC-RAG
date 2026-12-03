import csv
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ragas_evaluation import (
    METRIC_NAMES,
    _load_dataset,
    _load_resume_state,
    _local_evaluation_environment,
    _create_metrics,
    _call_with_rate_limit_retry,
    _find_rate_limit_error,
    _rate_limit_retry_delay,
    _score_payload,
    _score_case,
    _summarize_results,
    _validate_completed_prefix,
    _write_results_csv,
)
from hr_assistant.tools import create_search_tool


class StubMetric:
    def __init__(self, value=0.75):
        self.value = value
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.value, reason="test score")


def make_metrics():
    return {name: StubMetric() for name in METRIC_NAMES}


class RagasEvaluationTests(unittest.IsolatedAsyncioTestCase):
    def test_loads_versioned_policy_dataset_and_unanswerable_cases(self):
        rows, digest = _load_dataset()

        self.assertEqual(len(rows), 38)
        self.assertEqual(len(digest), 64)
        self.assertEqual(sum(not row["sources"] for row in rows), 3)

    def test_local_environment_disables_and_restores_tracing(self):
        names = (
            "LANGSMITH_TRACING",
            "LANGCHAIN_TRACING_V2",
            "RAGAS_DO_NOT_TRACK",
        )
        original = {name: os.environ.get(name) for name in names}
        try:
            os.environ.update({name: "enabled" for name in names})
            with _local_evaluation_environment():
                self.assertEqual(os.environ["LANGSMITH_TRACING"], "false")
                self.assertEqual(os.environ["LANGCHAIN_TRACING_V2"], "false")
                self.assertEqual(os.environ["RAGAS_DO_NOT_TRACK"], "true")
            for name in names:
                self.assertEqual(os.environ[name], "enabled")
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_rejects_duplicate_ids(self):
        row = {
            "id": "duplicate",
            "question": "Question?",
            "expected_answer": "Answer.",
            "sources": [],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "dataset.jsonl"
            path.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate dataset id"):
                _load_dataset(path)

    def test_resume_loads_matching_partial_results(self):
        run_id = "20261203T130355Z_70a53b62"
        cases = [{"id": "HR-001"}, {"id": "HR-002"}]
        snapshot = b'{"id":"HR-001"}\n{"id":"HR-002"}\n'
        dataset_hash = hashlib.sha256(snapshot).hexdigest()

        with tempfile.TemporaryDirectory() as temporary_directory:
            experiments = Path(temporary_directory)
            run_directory = experiments / run_id
            run_directory.mkdir()
            (run_directory / "dataset.jsonl").write_bytes(snapshot)
            (run_directory / "metadata.json").write_text(
                json.dumps(
                    {
                        "status": "cancelled",
                        "dataset_sha256": dataset_hash,
                        "question_count": 2,
                    }
                ),
                encoding="utf-8",
            )
            (run_directory / "results.json").write_text(
                json.dumps([{"id": "HR-001"}]),
                encoding="utf-8",
            )

            with patch("ragas_evaluation.EXPERIMENTS_DIR", experiments):
                resumed_directory, metadata, results = _load_resume_state(
                    run_id,
                    cases,
                    dataset_hash,
                )

        self.assertEqual(resumed_directory, run_directory)
        self.assertEqual(metadata["status"], "cancelled")
        self.assertEqual([result["id"] for result in results], ["HR-001"])

    def test_resume_rejects_results_that_are_not_a_dataset_prefix(self):
        with self.assertRaisesRegex(ValueError, "not a matching prefix"):
            _validate_completed_prefix(
                [{"id": "HR-001"}, {"id": "HR-002"}],
                [{"id": "HR-002"}],
            )

    def test_non_finite_scores_are_not_reported_as_numbers(self):
        score = _score_payload(SimpleNamespace(value=math.nan, reason=None))

        self.assertEqual(score["status"], "not_applicable")
        self.assertIsNone(score["score"])
        self.assertIsNone(score["score_percent"])

    async def test_scores_all_metrics_when_sources_and_context_exist(self):
        metrics = make_metrics()
        case = {
            "id": "HR-001",
            "question": "What is the policy?",
            "expected_answer": "Employees receive the benefit.",
            "sources": ["data/hr_policy_001_attendance.txt"],
        }

        result = await _score_case(
            case,
            "Employees receive the benefit.",
            ["Employees receive the benefit."],
            metrics,
        )

        self.assertEqual(set(result["scores"]), set(METRIC_NAMES))
        self.assertTrue(
            all(score["score_percent"] == 75.0 for score in result["scores"].values())
        )
        self.assertTrue(all(metric.calls for metric in metrics.values()))

    async def test_unanswerable_case_marks_context_metrics_not_applicable(self):
        metrics = make_metrics()
        case = {
            "id": "HR-036",
            "question": "What is the confidential hotline number?",
            "expected_answer": "I don't know",
            "sources": [],
        }

        result = await _score_case(case, "I don't know", [], metrics)

        self.assertEqual(result["scores"]["faithfulness"]["status"], "not_applicable")
        for name in ("context_precision", "context_recall"):
            self.assertEqual(result["scores"][name]["status"], "not_applicable")
            self.assertFalse(metrics[name].calls)
        self.assertTrue(metrics["answer_relevancy"].calls)
        self.assertTrue(metrics["factual_correctness"].calls)

    async def test_jina_generated_question_embeddings_are_batched(self):
        from openai import AsyncOpenAI

        class FakeJinaEmbeddings:
            def __init__(self):
                self.sync_batches = []
                self.async_batches = []

            def embed_documents(self, texts):
                self.sync_batches.append(texts)
                return [[0.1, 0.2] for _ in texts]

            async def aembed_documents(self, texts):
                self.async_batches.append(texts)
                return [[0.1, 0.2] for _ in texts]

        config = SimpleNamespace(
            LLM_MODEL_NAME="openai/gpt-oss-20b",
            LLM_MAX_OUTPUT_TOKENS=256,
            JINA_API_KEY="offline-test",
            EMBEDDING_MODEL_NAME="jina-embeddings-v2-base-en",
        )
        fake_jina = FakeJinaEmbeddings()
        with _local_evaluation_environment():
            async with AsyncOpenAI(
                api_key="offline-test",
                base_url="https://api.groq.com/openai/v1",
            ) as client:
                metrics = _create_metrics(config, client)
                embeddings = metrics["answer_relevancy"].embeddings
                embeddings._jina_embeddings = fake_jina

                values = await embeddings.aembed_texts(["question one", "question two"])

        self.assertEqual(fake_jina.async_batches, [["question one", "question two"]])
        self.assertEqual(len(values), 2)

    async def test_rate_limit_retry_waits_for_provider_reset(self):
        rate_limit_error = RuntimeError("Please try again in 1.5s.")
        rate_limit_error.status_code = 429
        wrapped_error = RuntimeError("Instructor exhausted retries.")
        wrapped_error.failed_attempts = [
            SimpleNamespace(exception=rate_limit_error)
        ]
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise wrapped_error
            return "success"

        self.assertIs(_find_rate_limit_error(wrapped_error), rate_limit_error)
        self.assertEqual(_rate_limit_retry_delay(rate_limit_error, 0), 2.5)
        retry_after_error = RuntimeError("Rate limited.")
        retry_after_error.status_code = 429
        retry_after_error.response = SimpleNamespace(
            headers={"retry-after": "4"}
        )
        self.assertEqual(_rate_limit_retry_delay(retry_after_error, 0), 5.0)
        with patch("ragas_evaluation.asyncio.sleep", new_callable=AsyncMock) as sleep:
            result = await _call_with_rate_limit_retry(operation, "test")

        self.assertEqual(result, "success")
        self.assertEqual(calls, 2)
        sleep.assert_awaited_once_with(2.5)

    async def test_non_rate_limit_errors_are_not_retried(self):
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            raise ValueError("invalid response")

        with patch("ragas_evaluation.asyncio.sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaisesRegex(ValueError, "invalid response"):
                await _call_with_rate_limit_retry(operation, "test")

        self.assertEqual(calls, 1)
        sleep.assert_not_awaited()

    async def test_summary_excludes_not_applicable_scores(self):
        metrics = make_metrics()
        result = await _score_case(
            {
                "id": "HR-036",
                "question": "What is the confidential hotline number?",
                "expected_answer": "I don't know",
                "sources": [],
            },
            "I don't know",
            [],
            metrics,
        )

        summary = _summarize_results([result])

        self.assertEqual(summary["question_count"], 1)
        self.assertEqual(
            summary["metrics"]["context_precision"]["scored_count"], 0
        )
        self.assertIsNone(summary["metrics"]["context_precision"]["mean"])
        self.assertEqual(
            summary["metrics"]["factual_correctness"]["mean_percent"], 75.0
        )

    async def test_csv_contains_scores_and_percentages_per_question(self):
        result = await _score_case(
            {
                "id": "HR-001",
                "question": "What is the policy?",
                "expected_answer": "Employees receive the benefit.",
                "sources": ["data/hr_policy_001_attendance.txt"],
            },
            "Employees receive the benefit.",
            ["Employees receive the benefit."],
            make_metrics(),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "results.csv"

            _write_results_csv(path, [result])

            with path.open(encoding="utf-8", newline="") as file:
                row = next(csv.DictReader(file))
        self.assertEqual(row["id"], "HR-001")
        self.assertEqual(row["factual_correctness_score"], "0.75")
        self.assertEqual(row["factual_correctness_percent"], "75.0")

    def test_search_tool_reports_the_chunks_it_returns(self):
        documents = [
            SimpleNamespace(page_content="Policy chunk one."),
            SimpleNamespace(page_content="Policy chunk two."),
        ]
        captured = []

        class FakeRetriever:
            def invoke(self, question):
                self.question = question
                return documents

        tool = create_search_tool(
            FakeRetriever(),
            on_retrieval=lambda chunks: captured.extend(chunks),
        )

        answer_context = tool.invoke({"question": "What is the policy?"})

        self.assertEqual(answer_context, "Policy chunk one.\n\nPolicy chunk two.")
        self.assertEqual(captured, documents)


if __name__ == "__main__":
    unittest.main()
