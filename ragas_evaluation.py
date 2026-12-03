"""Run a local RAGAS evaluation against the versioned HR policy dataset."""

from __future__ import annotations

import asyncio
import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import statistics
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, Awaitable, Callable, Generator, Mapping
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "hr_policy.jsonl"
EXPERIMENTS_DIR = PROJECT_ROOT / "evals" / "experiments"
LOGS_DIR = PROJECT_ROOT / "evals" / "logs"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
)

LOGGER = logging.getLogger("ragas_evaluation")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_dataset(path: Path = DEFAULT_DATASET_PATH) -> tuple[list[dict[str, Any]], str]:
    """Load and validate JSONL rows and their policy-source references."""
    dataset_path = Path(path)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    dataset_path = dataset_path.resolve()
    raw_bytes = dataset_path.read_bytes()
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for line_number, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {dataset_path} at line {line_number}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(f"Dataset line {line_number} must contain a JSON object")

        for field in ("id", "question", "expected_answer", "sources"):
            if field not in row:
                raise ValueError(f"Dataset line {line_number} is missing '{field}'")
        for field in ("id", "question", "expected_answer"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(
                    f"Dataset line {line_number} has an empty or invalid '{field}'"
                )
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate dataset id '{row['id']}'")
        seen_ids.add(row["id"])
        if not isinstance(row["sources"], list) or any(
            not isinstance(source, str) or not source.strip()
            for source in row["sources"]
        ):
            raise ValueError(
                f"Dataset line {line_number} 'sources' must be a list of paths"
            )

        for source in row["sources"]:
            source_path = (PROJECT_ROOT / source).resolve()
            try:
                source_path.relative_to(PROJECT_ROOT)
            except ValueError as exc:
                raise ValueError(
                    f"Dataset source '{source}' must stay inside the project"
                ) from exc
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Dataset source '{source}' from line {line_number} was not found"
                )
        rows.append(row)

    if not rows:
        raise ValueError(f"Dataset {dataset_path} contains no examples")
    return rows, hashlib.sha256(raw_bytes).hexdigest()


def _not_applicable(reason: str) -> dict[str, Any]:
    return {
        "score": None,
        "score_percent": None,
        "status": "not_applicable",
        "reason": reason,
    }


def _score_payload(result: Any) -> dict[str, Any]:
    value = getattr(result, "value", None)
    if value is None:
        return _not_applicable(
            getattr(result, "reason", None) or "Metric returned no score."
        )
    score = float(value)
    if not math.isfinite(score):
        return _not_applicable(
            getattr(result, "reason", None) or "Metric returned a non-finite score."
        )
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"RAGAS metric returned an out-of-range score: {score}")
    return {
        "score": score,
        "score_percent": round(score * 100, 2),
        "status": "scored",
        "reason": getattr(result, "reason", None),
    }


def _find_rate_limit_error(error: BaseException) -> BaseException | None:
    pending = [error]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if getattr(current, "status_code", None) == 429:
            return current
        for attempt in getattr(current, "failed_attempts", ()) or ():
            nested_error = getattr(attempt, "exception", None)
            if isinstance(nested_error, BaseException):
                pending.append(nested_error)
        for nested_error in (
            getattr(current, "__cause__", None),
            getattr(current, "__context__", None),
        ):
            if isinstance(nested_error, BaseException):
                pending.append(nested_error)
    return None


def _rate_limit_retry_delay(error: BaseException, attempt: int) -> float:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    retry_after = headers.get("retry-after")
    if retry_after is not None:
        try:
            return max(1.0, float(retry_after) + 1.0)
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(retry_after))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(
                    1.0,
                    (retry_at - datetime.now(timezone.utc)).total_seconds() + 1.0,
                )
            except (TypeError, ValueError, OverflowError):
                pass

    match = re.search(
        r"try again in\s+(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)",
        str(error),
        flags=re.IGNORECASE,
    )
    if match:
        return float(match.group(1)) + 1.0
    return min(5.0 * (2**attempt), 60.0)


async def _call_with_rate_limit_retry(
    operation: Callable[[], Awaitable[Any]],
    operation_name: str,
) -> Any:
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            return await operation()
        except Exception as exc:
            rate_limit_error = _find_rate_limit_error(exc)
            if rate_limit_error is None or attempt + 1 == max_attempts:
                raise
            delay = _rate_limit_retry_delay(rate_limit_error, attempt)
            LOGGER.warning(
                "%s was rate-limited; retrying in %.1f seconds (%d/%d)",
                operation_name,
                delay,
                attempt + 1,
                max_attempts - 1,
            )
            await asyncio.sleep(delay)
    raise RuntimeError("Rate-limit retry loop exited unexpectedly.")


async def _score_case(
    case: Mapping[str, Any],
    answer: str,
    contexts: list[str],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one generated answer and mark unsupported metrics explicitly."""
    question = case["question"]
    reference = case["expected_answer"]
    scores: dict[str, dict[str, Any]] = {}

    if contexts:
        scores["faithfulness"] = _score_payload(
            await metrics["faithfulness"].ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            )
        )
    else:
        scores["faithfulness"] = _not_applicable("No retrieved policy context.")

    scores["answer_relevancy"] = _score_payload(
        await metrics["answer_relevancy"].ascore(
            user_input=question,
            response=answer,
        )
    )

    if not case["sources"]:
        context_reason = "No gold policy sources are annotated for this unanswerable question."
        scores["context_precision"] = _not_applicable(context_reason)
        scores["context_recall"] = _not_applicable(context_reason)
    elif contexts:
        scores["context_precision"] = _score_payload(
            await metrics["context_precision"].ascore(
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts,
            )
        )
        scores["context_recall"] = _score_payload(
            await metrics["context_recall"].ascore(
                user_input=question,
                retrieved_contexts=contexts,
                reference=reference,
            )
        )
    else:
        no_context_reason = "No retrieved policy context."
        scores["context_precision"] = _not_applicable(no_context_reason)
        scores["context_recall"] = _not_applicable(no_context_reason)

    scores["factual_correctness"] = _score_payload(
        await metrics["factual_correctness"].ascore(
            response=answer,
            reference=reference,
        )
    )
    return {
        "id": case["id"],
        "question": question,
        "expected_answer": reference,
        "sources": case["sources"],
        "answer": answer,
        "retrieved_contexts": contexts,
        "scores": scores,
    }


def _summarize_results(results: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate each metric over scored examples, excluding N/A values."""
    summary: dict[str, Any] = {"question_count": len(results), "metrics": {}}
    for metric_name in METRIC_NAMES:
        scores = [
            record["scores"][metric_name]["score"]
            for record in results
            if record["scores"][metric_name]["status"] == "scored"
        ]
        metric_summary: dict[str, Any] = {
            "scored_count": len(scores),
            "not_applicable_count": len(results) - len(scores),
        }
        for statistic_name, statistic_value in (
            ("mean", statistics.mean(scores) if scores else None),
            ("median", statistics.median(scores) if scores else None),
            ("std_dev", statistics.stdev(scores) if len(scores) > 1 else None),
            ("min", min(scores) if scores else None),
            ("max", max(scores) if scores else None),
        ):
            metric_summary[statistic_name] = statistic_value
            metric_summary[f"{statistic_name}_percent"] = (
                round(statistic_value * 100, 2)
                if statistic_value is not None
                else None
            )
        summary["metrics"][metric_name] = metric_summary
    return summary


def _write_json(path: Path, value: Any) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _write_results_csv(path: Path, results: list[Mapping[str, Any]]) -> None:
    fieldnames = [
        "id",
        "question",
        "expected_answer",
        "answer",
        "sources",
        "retrieved_contexts",
    ]
    for metric_name in METRIC_NAMES:
        fieldnames.extend(
            (
                f"{metric_name}_score",
                f"{metric_name}_percent",
                f"{metric_name}_status",
                f"{metric_name}_reason",
            )
        )

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for result in results:
        row: dict[str, Any] = {
            key: result[key]
            for key in (
                "id",
                "question",
                "expected_answer",
                "answer",
            )
        }
        row["sources"] = json.dumps(result["sources"], ensure_ascii=False)
        row["retrieved_contexts"] = json.dumps(
            result["retrieved_contexts"], ensure_ascii=False
        )
        for metric_name, score in result["scores"].items():
            row[f"{metric_name}_score"] = score["score"]
            row[f"{metric_name}_percent"] = score["score_percent"]
            row[f"{metric_name}_status"] = score["status"]
            row[f"{metric_name}_reason"] = score["reason"]
        writer.writerow(row)

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    temporary_path.replace(path)


def _configure_logger(log_path: Path) -> None:
    for handler in LOGGER.handlers[:]:
        handler.close()
        LOGGER.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def _close_logger() -> None:
    for handler in LOGGER.handlers[:]:
        handler.flush()
        handler.close()
        LOGGER.removeHandler(handler)


@contextmanager
def _project_working_directory() -> Generator[None, None, None]:
    previous_directory = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        yield
    finally:
        os.chdir(previous_directory)


@contextmanager
def _local_evaluation_environment() -> Generator[None, None, None]:
    disabled_settings = {
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "RAGAS_DO_NOT_TRACK": "true",
    }
    original_settings = {
        name: os.environ.get(name) for name in disabled_settings
    }
    os.environ.update(disabled_settings)
    try:
        yield
    finally:
        for name, value in original_settings.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _create_metrics(config: Any, llm_client: Any) -> dict[str, Any]:
    from langchain_community.embeddings import JinaEmbeddings
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
        FactualCorrectness,
    )

    class JinaRagasEmbeddings(BaseRagasEmbedding):
        """Adapt the project's Jina LangChain embedding client to RAGAS."""

        def __init__(self, jina_embeddings: JinaEmbeddings):
            super().__init__()
            self._jina_embeddings = jina_embeddings

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            del kwargs
            return self._jina_embeddings.embed_query(text)

        def embed_texts(
            self, texts: list[str], **kwargs: Any
        ) -> list[list[float]]:
            del kwargs
            return self._jina_embeddings.embed_documents(texts)

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            del kwargs
            return await self._jina_embeddings.aembed_query(text)

        async def aembed_texts(
            self, texts: list[str], **kwargs: Any
        ) -> list[list[float]]:
            del kwargs
            return await self._jina_embeddings.aembed_documents(texts)

    ragas_llm = llm_factory(
        model=config.LLM_MODEL_NAME,
        provider="openai",
        client=llm_client,
        temperature=0.0,
        max_tokens=config.LLM_MAX_OUTPUT_TOKENS,
    )
    original_agenerate = ragas_llm.agenerate

    async def agenerate_with_rate_limit_retry(
        prompt: str,
        response_model: type[Any],
    ) -> Any:
        return await _call_with_rate_limit_retry(
            lambda: original_agenerate(prompt, response_model),
            "RAGAS judge request",
        )

    setattr(ragas_llm, "agenerate", agenerate_with_rate_limit_retry)
    jina_embeddings = JinaRagasEmbeddings(
        JinaEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            jina_api_key=config.JINA_API_KEY,
        )
    )
    return {
        "faithfulness": Faithfulness(llm=ragas_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=ragas_llm,
            embeddings=jina_embeddings,
        ),
        "context_precision": ContextPrecisionWithReference(
            llm=ragas_llm,
            name="context_precision",
        ),
        "context_recall": ContextRecall(llm=ragas_llm),
        "factual_correctness": FactualCorrectness(llm=ragas_llm),
    }


async def _evaluate_cases(
    cases: list[dict[str, Any]],
    agent: Any,
    captured_contexts: list[str],
    metrics: Mapping[str, Any],
    initial_results: list[dict[str, Any]],
    on_result: Callable[[list[dict[str, Any]]], None],
) -> list[dict[str, Any]]:
    from hr_assistant.pipeline import ask_hr_assistant

    results = list(initial_results)
    for index, case in enumerate(cases, start=1):
        if index <= len(initial_results):
            continue
        captured_contexts.clear()
        answer = ask_hr_assistant(agent, case["question"])
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Assistant returned an empty answer for {case['id']}")
        contexts = list(captured_contexts)
        result = await _score_case(case, answer, contexts, metrics)
        results.append(result)
        on_result(results)
        score_text = " | ".join(
            f"{name}={result['scores'][name]['score_percent']:.2f}%"
            if result["scores"][name]["score_percent"] is not None
            else f"{name}=N/A"
            for name in METRIC_NAMES
        )
        LOGGER.info("[%d/%d] %s | %s", index, len(cases), case["id"], score_text)
    return results


async def _run_model_evaluation(
    config: Any,
    cases: list[dict[str, Any]],
    agent: Any,
    captured_contexts: list[str],
    initial_results: list[dict[str, Any]],
    on_result: Callable[[list[dict[str, Any]]], None],
) -> list[dict[str, Any]]:
    from openai import AsyncOpenAI

    async with AsyncOpenAI(
        api_key=config.GROQ_API_KEY,
        base_url=GROQ_OPENAI_BASE_URL,
        timeout=60.0,
        max_retries=2,
    ) as llm_client:
        metrics = _create_metrics(config, llm_client)
        return await _evaluate_cases(
            cases,
            agent,
            captured_contexts,
            metrics,
            initial_results,
            on_result,
        )


def _validate_completed_prefix(
    cases: list[dict[str, Any]],
    completed_results: list[dict[str, Any]],
) -> None:
    if len(completed_results) > len(cases):
        raise ValueError("Saved experiment contains more results than the dataset.")
    if any(not isinstance(result, dict) for result in completed_results):
        raise ValueError("Every saved experiment result must be a JSON object.")
    expected_ids = [case["id"] for case in cases[: len(completed_results)]]
    completed_ids = [result.get("id") for result in completed_results]
    if completed_ids != expected_ids:
        raise ValueError(
            "Saved results are not a matching prefix of the current dataset; "
            "refusing to resume this experiment."
        )


def _load_resume_state(
    resume_run_id: str,
    cases: list[dict[str, Any]],
    dataset_hash: str,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    if not re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{8}", resume_run_id):
        raise ValueError("Invalid run id for resume.")

    run_directory = EXPERIMENTS_DIR / resume_run_id
    metadata_path = run_directory / "metadata.json"
    results_path = run_directory / "results.json"
    snapshot_path = run_directory / "dataset.jsonl"
    if not metadata_path.is_file() or not results_path.is_file():
        raise FileNotFoundError(f"Experiment '{resume_run_id}' cannot be resumed.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") not in {"cancelled", "failed"}:
        raise ValueError(
            f"Experiment '{resume_run_id}' has status "
            f"'{metadata.get('status')}' and is not resumable."
        )
    if metadata.get("dataset_sha256") != dataset_hash:
        raise ValueError("The evaluation dataset changed since this run was created.")
    if not snapshot_path.is_file() or hashlib.sha256(
        snapshot_path.read_bytes()
    ).hexdigest() != dataset_hash:
        raise ValueError("The saved dataset snapshot does not match the current dataset.")

    completed_results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(completed_results, list):
        raise ValueError("Saved experiment results must be a JSON list.")
    _validate_completed_prefix(cases, completed_results)
    if metadata.get("question_count") != len(cases):
        raise ValueError("The evaluation dataset question count changed.")
    return run_directory, metadata, completed_results


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    resume_run_id: str | None = None,
) -> Path:
    """Run all dataset questions and write local per-question and aggregate results."""
    cases, dataset_hash = _load_dataset(Path(dataset_path))
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if resume_run_id:
        run_directory, metadata, completed_results = _load_resume_state(
            resume_run_id,
            cases,
            dataset_hash,
        )
        run_id = resume_run_id
        previous_duration = float(metadata.get("duration_seconds", 0.0))
        log_path = LOGS_DIR / f"{run_id}.log"
        metadata.update(
            {
                "status": "running",
                "last_resumed_at": _utc_now(),
                "resume_count": metadata.get("resume_count", 0) + 1,
                "completed_question_count": len(completed_results),
            }
        )
        metadata.pop("cancellation_reason", None)
        metadata.pop("finished_at", None)
        metadata.pop("error_type", None)
    else:
        run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        run_directory = EXPERIMENTS_DIR / run_id
        run_directory.mkdir(parents=True, exist_ok=False)
        log_path = LOGS_DIR / f"{run_id}.log"
        dataset_source = Path(dataset_path)
        if not dataset_source.is_absolute():
            dataset_source = PROJECT_ROOT / dataset_source
        dataset_source = dataset_source.resolve()
        dataset_snapshot = run_directory / "dataset.jsonl"
        dataset_snapshot.write_bytes(dataset_source.read_bytes())
        try:
            dataset_source_reference = str(dataset_source.relative_to(PROJECT_ROOT))
        except ValueError:
            dataset_source_reference = str(dataset_source)
        completed_results = []
        previous_duration = 0.0
        metadata = {
            "experiment_id": run_id,
            "status": "running",
            "started_at": _utc_now(),
            "dataset_path": dataset_source_reference,
            "dataset_sha256": dataset_hash,
            "question_count": len(cases),
            "completed_question_count": 0,
            "resume_count": 0,
            "models": {},
            "packages": {
                package: version(package)
                for package in (
                    "ragas",
                    "langchain",
                    "langchain-community",
                    "langchain-groq",
                    "langsmith",
                )
            },
            "metrics": list(METRIC_NAMES),
        }

    _configure_logger(log_path)
    metadata_path = run_directory / "metadata.json"
    results_path = run_directory / "results.json"
    results_csv_path = run_directory / "results.csv"
    summary_path = run_directory / "summary.json"
    attempt_started_at = time.monotonic()
    _write_json(metadata_path, metadata)
    if not resume_run_id:
        _write_json(results_path, [])
        _write_results_csv(results_csv_path, [])
    LOGGER.info("Starting local RAGAS evaluation %s (%d questions)", run_id, len(cases))
    if completed_results:
        LOGGER.info(
            "Resuming after %d completed questions; %d remain",
            len(completed_results),
            len(cases) - len(completed_results),
        )

    results_so_far = list(completed_results)

    def save_partial_results(results: list[dict[str, Any]]) -> None:
        results_so_far[:] = results
        _write_json(results_path, results)
        _write_results_csv(results_csv_path, results)

    try:
        with _project_working_directory(), _local_evaluation_environment():
            from hr_assistant import config
            from hr_assistant.pipeline import build_hr_assistant

            missing_keys = [
                key
                for key, value in (
                    ("GROQ_API_KEY", config.GROQ_API_KEY),
                    ("JINA_API_KEY", config.JINA_API_KEY),
                )
                if not value
            ]
            if missing_keys:
                raise RuntimeError(
                    "Set the required API keys in the project .env: "
                    + ", ".join(missing_keys)
                )

            metadata["models"] = {
                "answer_generation": config.LLM_MODEL_NAME,
                "ragas_judge": config.LLM_MODEL_NAME,
                "embeddings": config.EMBEDDING_MODEL_NAME,
            }
            _write_json(metadata_path, metadata)
            if len(completed_results) < len(cases):
                captured_contexts: list[str] = []

                def capture_contexts(documents: list[Any]) -> None:
                    captured_contexts.extend(
                        document.page_content for document in documents
                    )

                agent = build_hr_assistant(on_retrieval=capture_contexts)
                results = asyncio.run(
                    _run_model_evaluation(
                        config,
                        cases,
                        agent,
                        captured_contexts,
                        completed_results,
                        save_partial_results,
                    )
                )
            else:
                results = completed_results
        summary = _summarize_results(results)
        _write_json(summary_path, summary)
        metadata.update(
            {
                "status": "completed",
                "finished_at": _utc_now(),
                "duration_seconds": round(
                    previous_duration + time.monotonic() - attempt_started_at,
                    2,
                ),
                "completed_question_count": len(results),
                "summary_path": str(summary_path.relative_to(PROJECT_ROOT)),
                "results_path": str(results_path.relative_to(PROJECT_ROOT)),
                "results_csv_path": str(results_csv_path.relative_to(PROJECT_ROOT)),
            }
        )
        _write_json(metadata_path, metadata)
        LOGGER.info("Evaluation completed. Results: %s", results_path)
        LOGGER.info("Aggregate scores: %s", json.dumps(summary["metrics"]))
        return run_directory
    except Exception as exc:
        metadata.update(
            {
                "status": "failed",
                "finished_at": _utc_now(),
                "duration_seconds": round(
                    previous_duration + time.monotonic() - attempt_started_at,
                    2,
                ),
                "completed_question_count": len(results_so_far),
                "error_type": type(exc).__name__,
            }
        )
        _write_json(metadata_path, metadata)
        LOGGER.error("Evaluation failed with %s; see the command traceback.", type(exc).__name__)
        raise
    finally:
        _close_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local HR RAGAS evaluation.")
    parser.add_argument(
        "--resume",
        metavar="RUN_ID",
        help="Resume a cancelled or failed local experiment by its run id.",
    )
    arguments = parser.parse_args()
    run_directory = run_evaluation(resume_run_id=arguments.resume)
    print(f"RAGAS evaluation artifacts saved to: {run_directory}")


if __name__ == "__main__":
    main()
