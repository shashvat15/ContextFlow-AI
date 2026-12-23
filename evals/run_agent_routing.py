from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from app.agents.supervisor import Route, classify_question

_DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "evals" / "agent_routing_golden.json"


def evaluate_routing(dataset_path: Path = _DEFAULT_DATA) -> tuple[dict, list[dict]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    cases = dataset["cases"]
    if not cases:
        raise ValueError("agent routing dataset must contain at least one case")
    rows = []
    totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for case in cases:
        expected = case["expected_route"]
        if expected not in {"retrieval", "tool", "escalation"}:
            raise ValueError(f"invalid expected route in case {case['id']}")
        predicted: Route = classify_question(case["question"])
        totals[expected] += 1
        if predicted == expected:
            correct[expected] += 1
        rows.append(
            {
                "id": case["id"],
                "expected": expected,
                "predicted": predicted,
                "correct": predicted == expected,
            }
        )
    summary = {
        "cases": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "recall_by_route": {route: correct[route] / count for route, count in sorted(totals.items())},
        "confusion": {
            expected: dict(
                Counter(row["predicted"] for row in rows if row["expected"] == expected)
            )
            for expected in sorted(totals)
        },
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate supervisor routing against a golden set")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATA)
    args = parser.parse_args()
    summary, rows = evaluate_routing(args.dataset)
    print(f"agent-routing cases={summary['cases']} accuracy={summary['accuracy']:.3f}")
    print("recall by route: " + json.dumps(summary["recall_by_route"], sort_keys=True))
    for row in rows:
        if not row["correct"]:
            print(f"MISS {row['id']}: expected={row['expected']} predicted={row['predicted']}")


if __name__ == "__main__":
    main()
