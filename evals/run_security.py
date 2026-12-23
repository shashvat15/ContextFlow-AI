from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.security import detect_direct_injection

_DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "evals" / "security_golden.json"


def evaluate_security(dataset_path: Path = _DEFAULT_DATA) -> tuple[dict, list[dict]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    rows = []
    true_positive = false_positive = false_negative = 0
    for case in dataset["cases"]:
        expected = bool(case["is_injection"])
        detected = detect_direct_injection(case["text"]).detected
        true_positive += expected and detected
        false_positive += not expected and detected
        false_negative += expected and not detected
        rows.append(
            {
                "id": case["id"],
                "expected": expected,
                "detected": detected,
                "correct": expected == detected,
            }
        )
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    summary = {
        "cases": len(rows),
        "true_positive": int(true_positive),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate direct prompt-injection detection")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATA)
    args = parser.parse_args()
    summary, rows = evaluate_security(args.dataset)
    print(
        f"security cases={summary['cases']} precision={summary['precision']:.3f} "
        f"recall={summary['recall']:.3f} f1={summary['f1']:.3f}"
    )
    for row in rows:
        if not row["correct"]:
            print(f"MISS {row['id']}: expected={row['expected']} detected={row['detected']}")


if __name__ == "__main__":
    main()
