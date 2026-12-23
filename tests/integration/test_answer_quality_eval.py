import json

import pytest

from app.gateway import GatewayResponse
from app.retrieval import HashingEmbeddings, InMemoryVectorIndex, KnowledgeService
from evals.run_answer_quality import evaluate_answer_quality, parse_judge_result


class EvaluationGateway:
    def complete(self, *, model, messages, **kwargs):
        if messages[0]["role"] == "system" and "evaluation judge" in messages[0]["content"]:
            text = '{"faithfulness":0.9,"relevance":0.8,"reason":"supported"}'
            return GatewayResponse(text, "fake", model, 10, 10)
        user_text = messages[1]["content"]
        citation_id = user_text.split("[cite:", 1)[1].split("]", 1)[0]
        return GatewayResponse(
            f"The document explains token refill. [cite:{citation_id}]", "fake", model, 10, 10
        )


def test_judge_scores_are_validated() -> None:
    result = parse_judge_result(
        '```json\n{"faithfulness":0.8,"relevance":1,"reason":"supported"}\n```'
    )
    assert result["faithfulness"] == 0.8
    with pytest.raises(ValueError, match="invalid relevance"):
        parse_judge_result('{"faithfulness":0.8,"relevance":2,"reason":"bad"}')


def test_answer_quality_eval_reports_mean_scores_and_hallucination_rate(tmp_path) -> None:
    dataset_path = tmp_path / "golden.json"
    dataset_path.write_text(
        json.dumps(
            {
                "tenant_id": "eval",
                "documents": [
                    {
                        "document_id": "limits",
                        "source_name": "limits.md",
                        "content": "A token bucket refills steadily and permits bursts.",
                    }
                ],
                "cases": [
                    {"id": "q1", "query": "How does the bucket refill?", "expected_document": "limits"}
                ],
            }
        ),
        encoding="utf-8",
    )
    summary, rows = evaluate_answer_quality(
        dataset_path,
        knowledge=KnowledgeService(HashingEmbeddings(), InMemoryVectorIndex()),
        gateway=EvaluationGateway(),
        model="judge-test",
    )
    assert summary["cases"] == 1
    assert summary["faithfulness"] == 0.9
    assert summary["answer_relevance"] == 0.8
    assert summary["hallucination_rate"] == 0
    assert rows[0]["id"] == "q1"
