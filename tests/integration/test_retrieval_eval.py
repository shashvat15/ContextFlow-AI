from pathlib import Path

from evals.run_retrieval import assert_baseline, evaluate


def test_golden_retrieval_set_has_50_cases_and_returns_measured_metrics() -> None:
    dataset = Path(__file__).resolve().parents[2] / "data" / "evals" / "retrieval_golden.json"
    summary, rows = evaluate(dataset, backend="memory")
    assert summary["cases"] == 50
    assert len(rows) == 50
    assert 0 <= summary["recall_at_1"] <= 1
    assert 0 <= summary["recall_at_3"] <= 1
    assert 0 <= summary["context_precision_at_3"] <= 1
    assert 0 <= summary["context_recall_at_3"] <= 1
    assert 0 <= summary["mrr"] <= 1
    baseline = dataset.parent / "baselines" / "retrieval_memory_hashing_fusion.json"
    assert_baseline(summary, baseline, dataset)
