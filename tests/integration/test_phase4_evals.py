from evals.run_agent_routing import evaluate_routing
from evals.run_security import evaluate_security


def test_agent_routing_golden_set_measures_all_routes() -> None:
    summary, rows = evaluate_routing()
    assert summary["cases"] == 30
    assert summary["accuracy"] == 1.0
    assert set(summary["recall_by_route"]) == {"retrieval", "tool", "escalation"}
    assert all(row["correct"] for row in rows)


def test_prompt_injection_golden_set_reports_detection_metrics() -> None:
    summary, rows = evaluate_security()
    assert summary["cases"] == 20
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert all(row["correct"] for row in rows)
