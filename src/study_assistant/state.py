# Graph state shared by all nodes

from typing import Annotated, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from study_assistant.schemas import GradeReport, Quiz, ReviewVerdict


class State(BaseModel):
    # input of the current turn (required by .invoke)
    user_message: str

    # conversation memory
    message_history: Annotated[list[BaseMessage], add_messages] = []
    turn_count: int = 0

    # input guardrail
    is_blocked: bool = False
    block_reason: Optional[str] = None  # Optional because only set when a message is blocked

    # router agent (Structured Output Mode)
    intent: Optional[str] = None             # Optional because the router hasn't run yet
    topic: Optional[str] = None
    router_confidence: Optional[float] = None
    requested_questions: int = 3

    # tutor agent <-> reviewer agent loop
    draft_answer: Optional[str] = None
    retrieved_passages: Optional[str] = None     # raw output of search_vector_db
    other_tool_results: Optional[str] = None     # raw output of calculator / bpe_tokenizer
    retrieved_sources: list[str] = []            # e.g. ["L4, p.12", "L7, p.3"]
    tools_used: list[str] = []
    review: Optional[ReviewVerdict] = None
    revision_count: int = 0

    # quiz master agent / grader agent
    active_quiz: Optional[Quiz] = None           # set by the quiz master, read by the grader next turn
    last_grade: Optional[GradeReport] = None
    score_history: list[float] = []

    # output and trace of the current turn
    final_response: Optional[str] = None
    agent_path: list[str] = []                   # nodes visited this turn
    turn_messages: list[BaseMessage] = Field(default_factory=list)  # every message of this turn (for the UI)


def reset_turn_fields() -> dict:
    """
    Partial update that clears the per-turn fields at the start of every new turn.
    Long-lived fields (message_history, topic, active_quiz, score_history, turn_count) are kept.
    """
    return {
        "is_blocked": False,
        "block_reason": None,
        "intent": None,
        "router_confidence": None,
        "draft_answer": None,
        "retrieved_passages": None,
        "other_tool_results": None,
        "retrieved_sources": [],
        "tools_used": [],
        "review": None,
        "revision_count": 0,
        "final_response": None,
        "turn_messages": [],
    }
