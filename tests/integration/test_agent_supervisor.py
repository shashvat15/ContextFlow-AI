from __future__ import annotations

from types import SimpleNamespace

from app.agents import (
    ConversationOwnershipError,
    PersistentAgentRuntime,
    SupervisorWorkflow,
    safe_calculate,
)


class FakeAnswers:
    def answer(self, *, question, team_id, user_id=None):
        return SimpleNamespace(
            answer=f"Grounded answer for {question} [cite:00000000-0000-0000-0000-000000000001]",
            sources=(),
        )


def test_supervisor_routes_retrieval_tool_and_escalation() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    workflow = SupervisorWorkflow(FakeAnswers(), checkpointer=InMemorySaver())
    retrieval = workflow.invoke(question="How do token buckets refill?", team_id="team-a", thread_id="t1")
    calculation = workflow.invoke(question="Calculate 19 * 7", team_id="team-a", thread_id="t2")
    escalation = workflow.invoke(question="Delete workspace team-a", team_id="team-a", thread_id="t3")
    assert retrieval["route"] == "retrieval"
    assert "Grounded answer" in retrieval["answer"]
    assert calculation["route"] == "tool"
    assert calculation["tool_result"] == "133"
    assert escalation["route"] == "escalation"
    assert escalation["requires_approval"] is True
    assert escalation["__interrupt__"][0].value["action"] == "Delete workspace team-a"
    assert [event["event_type"] for event in escalation["audit_events"]] == ["approval_requested"]
    assert escalation["audit_events"][0]["outcome"] == "pending"
    assert "Delete workspace team-a" not in str(escalation["audit_events"])
    approved = workflow.approve(approved=True, team_id="team-a", thread_id="t3")
    assert approved["approval_status"] == "approved"
    assert approved["requires_approval"] is False
    assert "no action executor is configured" in approved["answer"]
    assert [event["event_type"] for event in approved["audit_events"]] == [
        "approval_requested", "approval_decided",
    ]
    assert approved["audit_events"][-1]["outcome"] == "approved"


def test_approval_rejection_and_thread_owner_are_enforced() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    workflow = SupervisorWorkflow(FakeAnswers(), checkpointer=InMemorySaver())
    workflow.invoke(question="Delete workspace team-a", team_id="team-a", thread_id="t4")
    try:
        workflow.approve(approved=False, team_id="team-b", thread_id="t4")
        assert False, "expected approval ownership to be enforced"
    except ConversationOwnershipError:
        pass
    rejected = workflow.approve(approved=False, team_id="team-a", thread_id="t4")
    assert rejected["approval_status"] == "rejected"
    assert "No action has been performed" in rejected["answer"]


def test_agent_threads_are_bound_to_user_as_well_as_team() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    workflow = SupervisorWorkflow(FakeAnswers(), checkpointer=InMemorySaver())
    workflow.invoke(
        question="Calculate 2 + 2", team_id="team-a", user_id="user-a", thread_id="user-thread"
    )
    try:
        workflow.invoke(
            question="Calculate 3 + 3", team_id="team-a", user_id="user-b", thread_id="user-thread"
        )
        assert False, "expected cross-user thread access to be rejected"
    except ConversationOwnershipError:
        pass


def test_sqlite_checkpointer_persists_thread_history_and_enforces_owner(tmp_path) -> None:
    database = tmp_path / "checkpoints.sqlite"
    first = PersistentAgentRuntime.with_sqlite(FakeAnswers(), database)
    state = first.invoke(question="Calculate 2 + 3", team_id="team-a", thread_id="thread-1")
    assert len(state["history"]) == 2
    assert [event["event_type"] for event in state["audit_events"]] == ["route_selected", "tool_completed"]
    first.close()

    reopened = PersistentAgentRuntime.with_sqlite(FakeAnswers(), database)
    continued = reopened.invoke(question="Compute 4 * 5", team_id="team-a", thread_id="thread-1")
    assert len(continued["history"]) == 4
    assert [event["event_type"] for event in continued["audit_events"]] == [
        "route_selected", "tool_completed", "route_selected", "tool_completed",
    ]
    try:
        reopened.invoke(question="Calculate 7 + 1", team_id="team-b", thread_id="thread-1")
        assert False, "expected cross-team thread access to be rejected"
    except ConversationOwnershipError:
        pass
    reopened.close()


def test_calculator_rejects_code_and_bounds_exponents() -> None:
    assert safe_calculate("calculate -(8 + 4) / 3") == "-4.0"
    for question in (
        "calculate __import__('os').system('whoami')",
        "compute 2 ** 99",
        "calculate 999999999999999999999999999999999",
        "calculate 0.0001 ** -999",
    ):
        try:
            safe_calculate(question)
            assert False, "expected unsafe arithmetic to be rejected"
        except ValueError:
            pass
