from __future__ import annotations

from pathlib import Path

from app.agents.supervisor import SupervisorWorkflow
from app.generation import GroundedAnswerService


class PersistentAgentRuntime:
    def __init__(self, workflow: SupervisorWorkflow, context_manager):
        self.workflow = workflow
        self._context_manager = context_manager

    @classmethod
    def with_sqlite(cls, answers: GroundedAnswerService, database_path: str | Path):
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
        except ImportError as exc:
            raise RuntimeError("install the 'agents' extra to enable persistent agent state") from exc
        path = Path(database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        context_manager = SqliteSaver.from_conn_string(str(path))
        checkpointer = context_manager.__enter__()
        return cls(SupervisorWorkflow(answers, checkpointer=checkpointer), context_manager)

    def close(self) -> None:
        if self._context_manager is not None:
            self._context_manager.__exit__(None, None, None)
            self._context_manager = None

    def invoke(self, *, question: str, team_id: str, thread_id: str, user_id: str | None = None) -> dict:
        return self.workflow.invoke(
            question=question, team_id=team_id, thread_id=thread_id, user_id=user_id
        )

    def approve(
        self, *, approved: bool, team_id: str, thread_id: str, user_id: str | None = None
    ) -> dict:
        return self.workflow.approve(
            approved=approved, team_id=team_id, thread_id=thread_id, user_id=user_id
        )

