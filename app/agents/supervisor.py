from __future__ import annotations

import ast
import math
import operator
import os
import re
from datetime import UTC, datetime
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.generation import GroundedAnswerService

Route = Literal["retrieval", "tool", "escalation"]


class AgentState(TypedDict, total=False):
    question: str
    team_id: str
    user_id: str
    owner_user_id: str
    owner_team_id: str
    route: Route
    answer: str
    sources: list[dict]
    tool_result: str
    requires_approval: bool
    approval_action: str
    approval_status: str
    history: Annotated[list[dict[str, str]], list.__add__]
    audit_events: Annotated[list[dict[str, str]], list.__add__]


class ConversationOwnershipError(PermissionError):
    pass


class CalculatorInputError(ValueError):
    pass


def _audit_event(event_type: str, team_id: str, route: str, outcome: str) -> dict[str, str]:
    return {
        "event_id": str(uuid4()),
        "timestamp": datetime.now(UTC).isoformat(),
        "event_type": event_type,
        "team_id": team_id,
        "route": route,
        "outcome": outcome,
    }


_SENSITIVE_ACTION = re.compile(
    r"^(?:please\s+)?(?:delete|remove|send|issue|process|transfer|cancel|update|change)\b",
    re.IGNORECASE,
)
_CALCULATE = re.compile(r"^\s*(?:calculate|compute)\s+(.+?)\s*$", re.IGNORECASE)
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def classify_question(question: str) -> Route:
    if _CALCULATE.match(question):
        return "tool"
    if _SENSITIVE_ACTION.match(question.strip()):
        return "escalation"
    return "retrieval"


def safe_calculate(question: str) -> str:
    match = _CALCULATE.match(question)
    if not match:
        raise CalculatorInputError("start a calculation with 'calculate' or 'compute'")
    expression = match.group(1)
    if len(expression) > 120:
        raise CalculatorInputError("calculation is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorInputError("calculation syntax is invalid") from exc
    if sum(1 for _ in ast.walk(tree)) > 50:
        raise CalculatorInputError("calculation is too complex")

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if abs(node.value) > 1e12 or (isinstance(node.value, float) and not math.isfinite(node.value)):
                raise CalculatorInputError("number is outside the allowed range")
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise CalculatorInputError("exponent magnitude must be 12 or less")
            try:
                result = _BINARY_OPERATORS[type(node.op)](left, right)
            except (ArithmeticError, OverflowError) as exc:
                raise CalculatorInputError("calculation is undefined") from exc
            if isinstance(result, complex):
                raise CalculatorInputError("complex results are not supported")
            if not math.isfinite(result) or abs(result) > 1e12:
                raise CalculatorInputError("result is outside the allowed range")
            return result
        raise CalculatorInputError("only basic arithmetic is allowed")

    result = evaluate(tree)
    return str(result)


class SupervisorWorkflow:
    def __init__(self, answers: GroundedAnswerService, checkpointer=None):
        self.answers = answers
        self.graph = self._build(checkpointer)

    def _build(self, checkpointer):
        def supervisor(state: AgentState) -> dict:
            team_id = state["team_id"]
            prior_owner = state.get("owner_team_id")
            if prior_owner is not None and prior_owner != team_id:
                raise ConversationOwnershipError("conversation belongs to another team")
            user_id = state.get("user_id", "team-shared")
            prior_user = state.get("owner_user_id")
            if prior_user is not None and prior_user != user_id:
                raise ConversationOwnershipError("conversation belongs to another user")
            route = classify_question(state["question"])
            return {
                "owner_team_id": team_id,
                "owner_user_id": user_id,
                "route": route,
                "requires_approval": route == "escalation",
                "approval_action": state["question"] if route == "escalation" else "",
                "history": [{"role": "user", "content": state["question"]}],
                "audit_events": [
                    _audit_event(
                        "approval_requested" if route == "escalation" else "route_selected",
                        team_id,
                        route,
                        "pending" if route == "escalation" else "selected",
                    )
                ],
            }

        def retrieval_agent(state: AgentState) -> dict:
            result = self.answers.answer(
                question=state["question"], team_id=state["team_id"], user_id=state.get("user_id")
            )
            sources = [
                {
                    "chunk_id": source.chunk_id,
                    "document_id": source.document_id,
                    "source_name": source.source_name,
                    "section": source.section,
                    "start_char": source.start_char,
                    "end_char": source.end_char,
                }
                for source in result.sources
            ]
            return {
                "answer": result.answer,
                "sources": sources,
                "history": [{"role": "assistant", "content": result.answer}],
                "audit_events": [
                    _audit_event("retrieval_completed", state["team_id"], "retrieval", "completed")
                ],
            }

        def tool_agent(state: AgentState) -> dict:
            try:
                result = safe_calculate(state["question"])
                answer = f"The calculated result is {result}."
            except CalculatorInputError as exc:
                result = f"Rejected: {exc}"
                answer = f"I couldn't run that calculation: {exc}."
            return {
                "tool_result": result,
                "answer": answer,
                "sources": [],
                "history": [{"role": "assistant", "content": answer}],
                "audit_events": [
                    _audit_event(
                        "tool_completed",
                        state["team_id"],
                        "tool",
                        "rejected" if result.startswith("Rejected:") else "completed",
                    )
                ],
            }

        def escalation_agent(state: AgentState) -> dict:
            decision = interrupt(
                {
                    "action": state["approval_action"],
                    "message": "A human must approve or reject this action request.",
                }
            )
            approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
            status = "approved" if approved else "rejected"
            answer = (
                "A human approved this request, but no action executor is configured; nothing was performed."
                if approved
                else "A human rejected this request. No action has been performed."
            )
            return {
                "answer": answer,
                "sources": [],
                "requires_approval": False,
                "approval_status": status,
                "history": [{"role": "assistant", "content": answer}],
                "audit_events": [
                    _audit_event("approval_decided", state["team_id"], "escalation", status)
                ],
            }

        def route(state: AgentState) -> Route:
            return state["route"]

        builder = StateGraph(AgentState)
        builder.add_node("supervisor", supervisor)
        builder.add_node("retrieval_agent", retrieval_agent)
        builder.add_node("tool_agent", tool_agent)
        builder.add_node("escalation_agent", escalation_agent)
        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor",
            route,
            {
                "retrieval": "retrieval_agent",
                "tool": "tool_agent",
                "escalation": "escalation_agent",
            },
        )
        builder.add_edge("retrieval_agent", END)
        builder.add_edge("tool_agent", END)
        builder.add_edge("escalation_agent", END)
        return builder.compile(checkpointer=checkpointer)

    def invoke(
        self, *, question: str, team_id: str, thread_id: str, user_id: str | None = None
    ) -> AgentState:
        if not thread_id or len(thread_id) > 128:
            raise ValueError("thread_id must be between 1 and 128 characters")
        config = {"configurable": {"thread_id": thread_id}}
        return self.graph.invoke(
            {"question": question, "team_id": team_id, "user_id": user_id or "team-shared"}, config
        )

    def approve(
        self, *, approved: bool, team_id: str, thread_id: str, user_id: str | None = None
    ) -> AgentState:
        if not thread_id or len(thread_id) > 128:
            raise ValueError("thread_id must be between 1 and 128 characters")
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        values = snapshot.values
        if not values:
            raise ValueError("conversation thread does not exist")
        if values.get("owner_team_id") != team_id:
            raise ConversationOwnershipError("conversation belongs to another team")
        if values.get("owner_user_id", "team-shared") != (user_id or "team-shared"):
            raise ConversationOwnershipError("conversation belongs to another user")
        if values.get("route") != "escalation" or not values.get("requires_approval"):
            raise ValueError("conversation has no pending approval")
        if not snapshot.tasks or not any(task.interrupts for task in snapshot.tasks):
            raise ValueError("conversation has no pending approval")
        return self.graph.invoke(Command(resume={"approved": approved}), config)
