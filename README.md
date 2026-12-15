# rag-eval-kit

**Small, offline-first regression checks for retrieval-augmented generation (RAG).**

`rag-eval-kit` compares a JSONL test set with your pipeline's recorded answers, retrieved document IDs, and citations. It produces a readable JSON report with transparent checks for answer coverage, retrieval recall, citation precision, and abstention behavior. It runs locally, uses only the Python standard library at runtime, and does not send data to an API.

> The bundled examples are synthetic fixtures for demonstrating the format and metrics. They are not a benchmark of any model or production system.

## Quick start

Requires Python 3.10 or later.

```bash
python -m pip install .
rag-eval-kit evaluate \
  --cases examples/cases.jsonl \
  --outputs examples/outputs.jsonl \
  --report report.json
```

The command prints a short summary and writes case-level results to `report.json`. You can also run it without installing the package:

```bash
PYTHONPATH=src python -m rag_eval_kit evaluate \
  --cases examples/cases.jsonl \
  --outputs examples/outputs.jsonl \
  --report report.json
```

To evaluate your own pipeline, export one case record and one output record per line. Keep `case_id` values aligned with case `id` values.

### Case record (`cases.jsonl`)

```json
{"id":"hours-1","question":"When is support open?","answerable":true,"expected_answer_terms":["weekdays","9 am"],"relevant_doc_ids":["support-hours"]}
```

### Output record (`outputs.jsonl`)

```json
{"case_id":"hours-1","answer":"Support is open weekdays from 9 AM to 5 PM.","abstained":false,"retrieved_doc_ids":["support-hours"],"cited_doc_ids":["support-hours"]}
```

`expected_answer_terms` are short phrases checked with case-insensitive, punctuation-insensitive matching. For unanswerable cases, set `answerable` to `false`, use empty term and relevant-document lists, and record whether the system abstained. The tool does not decide answerability for you; it evaluates the labels you provide.

## Metrics

- **Abstention accuracy:** fraction of cases where `abstained` matches the case label (`answerable: false` means the expected behavior is abstention).
- **Mean answer-term coverage:** fraction of expected phrases found in each answer, averaged over answerable cases with at least one expected phrase.
- **Mean retrieval recall:** fraction of labeled relevant document IDs present in `retrieved_doc_ids`, averaged over cases that have relevant documents.
- **Mean citation precision:** fraction of `cited_doc_ids` that are in the case's labeled relevant-document set, averaged over cases with relevant documents. No citations on a case with relevant documents scores 0.

Per-case metrics are included in the report. A metric is `null` when it has no applicable examples. Values are deterministic and rounded to four decimal places.

## What it is—and is not

This is a small regression-testing utility, not an LLM judge or a complete RAG benchmark. It does not measure semantic equivalence, factual correctness, ranking quality beyond labeled-document recall, or whether labels are sound. Review the test set and inspect failure cases before drawing conclusions. The example outputs include a deliberate retrieval miss so the report demonstrates a non-perfect score.

The project has no runtime dependencies, does not make network requests, and does not require an API key. It currently supports JSONL input and JSON output only.

## Development

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the tests and example command on Python 3.10, 3.11, and 3.12. Contributions that add a metric should include a fixture, a test, and a plain-language note about what the metric can and cannot show.

## License

MIT. See [LICENSE](LICENSE).
