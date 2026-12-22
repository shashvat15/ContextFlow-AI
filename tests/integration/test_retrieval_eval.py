from pathlib import Path

from evals.run_retrieval import evaluate


def test_golden_retrieval_set_has_30_cases_and_returns_measured_metrics() -> None:
    dataset = Path(__file__).resolve().parents[2] / "data" / "evals" / "retrieval_golden.json"
    summary, rows = evaluate(dataset, backend="memory")
    assert summary["cases"] == 30
    assert len(rows) == 30
    assert 0 <= summary["recall_at_1"] <= 1
    assert 0 <= summary["recall_at_3"] <= 1
    assert 0 <= summary["mrr"] <= 1
