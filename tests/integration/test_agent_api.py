from fastapi.testclient import TestClient

from app.agents import PersistentAgentRuntime
from app.gateway import DemoGatewayClient
from app.main import create_app
from app.retrieval import HashingEmbeddings, InMemoryVectorIndex, KnowledgeService


class UnusedAnswers:
    def answer(self, *, question, team_id):
        raise AssertionError("calculator route should not call retrieval")


def test_agent_chat_api_persists_tool_route_and_resumes_approval(tmp_path) -> None:
    runtime = PersistentAgentRuntime.with_sqlite(UnusedAnswers(), tmp_path / "agent.sqlite")
    knowledge = KnowledgeService(HashingEmbeddings(), InMemoryVectorIndex())
    client = TestClient(create_app(knowledge, DemoGatewayClient(), runtime))
    first = client.post("/agent/chat", json={
        "tenant_id": "team-a", "thread_id": "thread-api", "question": "Calculate 6 * 7",
    })
    second = client.post("/agent/chat", json={
        "tenant_id": "team-a", "thread_id": "thread-api", "question": "Please delete workspace old-team",
    })
    assert first.status_code == 200
    assert first.json()["tool_result"] == "42"
    assert second.status_code == 200
    assert second.json()["requires_approval"] is True
    assert second.json()["pending_approval"][0]["action"] == "Please delete workspace old-team"
    assert len(second.json()["history"]) == 3
    assert [event["event_type"] for event in second.json()["audit_events"]] == [
        "route_selected", "tool_completed", "approval_requested",
    ]
    approval = client.post("/agent/approval", json={
        "tenant_id": "team-a", "thread_id": "thread-api", "approved": True,
    })
    assert approval.status_code == 200
    assert approval.json()["approval_status"] == "approved"
    assert "nothing was performed" in approval.json()["answer"]
    assert len(approval.json()["history"]) == 4
    assert approval.json()["audit_events"][-1]["event_type"] == "approval_decided"
    assert approval.json()["audit_events"][-1]["outcome"] == "approved"
    runtime.close()
