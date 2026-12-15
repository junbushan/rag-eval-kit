from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_eval_kit.core import EvaluationError, evaluate, load_cases, load_outputs


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = [
            {
                "id": "known",
                "question": "What is the policy?",
                "answerable": True,
                "expected_answer_terms": ["14 days", "unused items"],
                "relevant_doc_ids": ["policy", "returns"],
            },
            {
                "id": "unknown",
                "question": "What is the moon made of?",
                "answerable": False,
                "expected_answer_terms": [],
                "relevant_doc_ids": [],
            },
        ]
        self.outputs = [
            {
                "case_id": "known",
                "answer": "Unused items can be returned within 14 DAYS.",
                "abstained": False,
                "retrieved_doc_ids": ["policy"],
                "cited_doc_ids": ["policy", "unknown-source"],
            },
            {
                "case_id": "unknown",
                "answer": "",
                "abstained": True,
                "retrieved_doc_ids": [],
                "cited_doc_ids": [],
            },
        ]

    def test_calculates_transparent_metrics(self) -> None:
        report = evaluate(self.cases, self.outputs)
        self.assertEqual(report["summary"]["case_count"], 2)
        self.assertEqual(report["summary"]["abstention_accuracy"], 1.0)
        self.assertEqual(report["summary"]["mean_answer_term_coverage"], 1.0)
        self.assertEqual(report["summary"]["mean_retrieval_recall"], 0.5)
        self.assertEqual(report["summary"]["mean_citation_precision"], 0.5)
        self.assertEqual(report["cases"][1]["answer_term_coverage"], None)

    def test_detects_wrong_abstention(self) -> None:
        self.outputs[1]["abstained"] = False
        report = evaluate(self.cases, self.outputs)
        self.assertEqual(report["summary"]["abstention_accuracy"], 0.5)

    def test_rejects_missing_and_extra_outputs(self) -> None:
        with self.assertRaisesRegex(EvaluationError, "missing outputs for: unknown"):
            evaluate(self.cases, self.outputs[:1])
        extra = self.outputs + [dict(self.outputs[0], case_id="not-a-case")]
        with self.assertRaisesRegex(EvaluationError, "unknown case IDs"):
            evaluate(self.cases, extra)

    def test_rejects_duplicate_case_ids(self) -> None:
        duplicate = self.cases + [dict(self.cases[0])]
        with self.assertRaisesRegex(EvaluationError, "case IDs must be unique"):
            evaluate(duplicate, self.outputs)

    def test_rejects_duplicate_outputs(self) -> None:
        duplicate = self.outputs + [dict(self.outputs[0])]
        with self.assertRaisesRegex(EvaluationError, "duplicate output"):
            evaluate(self.cases, duplicate)

    def test_loads_jsonl_and_validates_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cases_path = Path(temp_dir) / "cases.jsonl"
            outputs_path = Path(temp_dir) / "outputs.jsonl"
            cases_path.write_text(
                json.dumps(self.cases[0], ensure_ascii=False) + "\n\n",
                encoding="utf-8",
            )
            outputs_path.write_text(
                json.dumps(self.outputs[0], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(len(load_cases(cases_path)), 1)
            self.assertEqual(len(load_outputs(outputs_path)), 1)

    def test_reports_malformed_jsonl_line(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cases_path = Path(temp_dir) / "cases.jsonl"
            cases_path.write_text('{"id":\n', encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, r"cases:1: invalid JSON"):
                load_cases(cases_path)

    def test_rejects_invalid_boolean_label(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cases_path = Path(temp_dir) / "cases.jsonl"
            invalid = dict(self.cases[0], answerable="true")
            cases_path.write_text(json.dumps(invalid) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "answerable.*true or false"):
                load_cases(cases_path)


if __name__ == "__main__":
    unittest.main()
