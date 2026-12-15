"""Deterministic, dependency-free metrics for small RAG evaluation runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class EvaluationError(ValueError):
    """Raised when input records are malformed or do not match."""


def _read_jsonl(path: str | Path, label: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise EvaluationError(
                        f"{label}:{line_number}: invalid JSON ({exc.msg})"
                    ) from exc
                if not isinstance(record, dict):
                    raise EvaluationError(
                        f"{label}:{line_number}: each JSONL row must be an object"
                    )
                records.append(record)
    except OSError as exc:
        raise EvaluationError(f"cannot read {label} file {path}: {exc}") from exc
    return records


def _require_string(record: dict[str, Any], field: str, row: int) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(f"row {row}: '{field}' must be a non-empty string")
    return value


def _require_string_list(record: dict[str, Any], field: str, row: int) -> list[str]:
    value = record.get(field)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise EvaluationError(f"row {row}: '{field}' must be a list of non-empty strings")
    return value


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate evaluation cases from a UTF-8 JSONL file."""
    records = _read_jsonl(path, "cases")
    for row, record in enumerate(records, start=1):
        _require_string(record, "id", row)
        _require_string(record, "question", row)
        if not isinstance(record.get("answerable"), bool):
            raise EvaluationError(f"row {row}: 'answerable' must be true or false")
        _require_string_list(record, "expected_answer_terms", row)
        _require_string_list(record, "relevant_doc_ids", row)
    return records


def load_outputs(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate system outputs from a UTF-8 JSONL file."""
    records = _read_jsonl(path, "outputs")
    for row, record in enumerate(records, start=1):
        _require_string(record, "case_id", row)
        if not isinstance(record.get("answer"), str):
            raise EvaluationError(f"row {row}: 'answer' must be a string")
        if not isinstance(record.get("abstained"), bool):
            raise EvaluationError(f"row {row}: 'abstained' must be true or false")
        _require_string_list(record, "retrieved_doc_ids", row)
        _require_string_list(record, "cited_doc_ids", row)
    return records


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def _term_coverage(answer: str, terms: list[str]) -> float | None:
    if not terms:
        return None
    normalized_answer = f" {_normalize(answer)} "
    matched = sum(
        f" {_normalize(term)} " in normalized_answer
        for term in terms
    )
    return matched / len(terms)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def evaluate(
    cases: list[dict[str, Any]], outputs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare case and output records and return a JSON-serializable report.

    Metrics are intentionally simple and transparent: exact normalized term
    matching, relevant-document recall, citation precision, and abstention
    accuracy. They are useful for regression checks, not a substitute for
    human review or semantic judging.
    """
    case_by_id = {case["id"]: case for case in cases}
    output_by_id: dict[str, dict[str, Any]] = {}
    if len(case_by_id) != len(cases):
        raise EvaluationError("case IDs must be unique")
    for output in outputs:
        case_id = output["case_id"]
        if case_id in output_by_id:
            raise EvaluationError(f"duplicate output for case '{case_id}'")
        output_by_id[case_id] = output

    missing = sorted(set(case_by_id) - set(output_by_id))
    extra = sorted(set(output_by_id) - set(case_by_id))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing outputs for: {', '.join(missing)}")
        if extra:
            details.append(f"outputs have unknown case IDs: {', '.join(extra)}")
        raise EvaluationError("; ".join(details))

    case_results: list[dict[str, Any]] = []
    abstention_correct: list[float] = []
    term_coverages: list[float] = []
    retrieval_recalls: list[float] = []
    citation_precisions: list[float] = []

    for case_id in case_by_id:
        case = case_by_id[case_id]
        output = output_by_id[case_id]
        answerable = case["answerable"]
        relevant = set(case["relevant_doc_ids"])
        retrieved = set(output["retrieved_doc_ids"])
        cited = set(output["cited_doc_ids"])
        should_abstain = not answerable
        abstention_ok = output["abstained"] == should_abstain
        abstention_correct.append(float(abstention_ok))

        term_coverage = (
            _term_coverage(output["answer"], case["expected_answer_terms"])
            if answerable
            else None
        )
        retrieval_recall = (
            len(relevant & retrieved) / len(relevant) if relevant else None
        )
        citation_precision = (
            len(relevant & cited) / len(cited) if cited else (0.0 if relevant else None)
        )

        if term_coverage is not None:
            term_coverages.append(term_coverage)
        if retrieval_recall is not None:
            retrieval_recalls.append(retrieval_recall)
        if citation_precision is not None:
            citation_precisions.append(citation_precision)

        case_results.append(
            {
                "case_id": case_id,
                "answerable": answerable,
                "abstention_correct": abstention_ok,
                "answer_term_coverage": (
                    round(term_coverage, 4) if term_coverage is not None else None
                ),
                "retrieval_recall": (
                    round(retrieval_recall, 4) if retrieval_recall is not None else None
                ),
                "citation_precision": (
                    round(citation_precision, 4)
                    if citation_precision is not None
                    else None
                ),
            }
        )

    return {
        "schema_version": 1,
        "summary": {
            "case_count": len(cases),
            "abstention_accuracy": _mean(abstention_correct),
            "mean_answer_term_coverage": _mean(term_coverages),
            "mean_retrieval_recall": _mean(retrieval_recalls),
            "mean_citation_precision": _mean(citation_precisions),
        },
        "cases": case_results,
    }
