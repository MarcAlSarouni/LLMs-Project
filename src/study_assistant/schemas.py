"""
Pydantic schemas used in Structured Output Mode (SOM).

The LLM is forced (via `llm.with_structured_output(Schema)`) to return JSON matching these
models; Pydantic then validates types, ranges and cross-field constraints. If validation fails
the agents retry and finally fall back to a safe default (see agents.py).
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

Intent = Literal["explain", "quiz", "grade", "chitchat", "out_of_scope"]


class RouterDecision(BaseModel):
    """Classification of the student's latest message, produced by the Router agent."""

    reasoning: str = Field(description="One or two sentences explaining the classification.")
    intent: Intent = Field(
        description=(
            "explain = a question about course content or a request for an explanation/calculation; "
            "quiz = the student asks to be quizzed/tested; "
            "grade = the student submits answers to the active quiz; "
            "chitchat = greetings, thanks, questions about the assistant itself or about their progress; "
            "out_of_scope = unrelated to the LLMs course, or a request to do graded homework/exam answers for them."
        )
    )
    topic: Optional[str] = Field(
        default=None, description="The course topic involved, e.g. 'BPE tokenization'. Null if none."
    )
    num_questions: int = Field(default=3, ge=1, le=5,
                               description="For quiz requests: how many questions (1-5).")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the intent label (0-1).")


class QuizQuestion(BaseModel):
    question: str = Field(description="The question text.")
    options: list[str] = Field(description="Exactly 4 answer options, without letter prefixes.")
    correct_index: int = Field(ge=0, le=3, description="Index (0-3) of the correct option.")
    explanation: str = Field(description="Why the correct option is right, citing the lecture.")
    source: str = Field(description="Lecture and page the question is based on, e.g. 'L4, p.12'.")

    @field_validator("options")
    @classmethod
    def four_distinct_options(cls, v: list[str]) -> list[str]:
        if len(v) != 4:
            raise ValueError("each question needs exactly 4 options")
        if len({o.strip().lower() for o in v}) != 4:
            raise ValueError("options must be distinct")
        return v


class Quiz(BaseModel):
    """A multiple-choice quiz grounded in the lecture slides, produced by the Quiz Master agent."""

    topic: str = Field(description="The quiz topic.")
    difficulty: Literal["easy", "medium", "hard"]
    questions: list[QuizQuestion] = Field(min_length=1, max_length=5)


class AnswerSheet(BaseModel):
    """The student's answers extracted from free text by the Grader agent."""

    answers: list[Optional[int]] = Field(
        description=("One entry per quiz question, in order: the chosen option index 0-3 "
                     "(A=0, B=1, C=2, D=3), or null if the student did not answer that question.")
    )


class QuestionFeedback(BaseModel):
    question_number: int = Field(ge=1)
    feedback: str = Field(description="Short feedback: why the student's choice is right/wrong.")


class GradeReport(BaseModel):
    """Feedback on a submitted quiz, produced by the Grader agent."""

    per_question: list[QuestionFeedback]
    weak_topics: list[str] = Field(description="Sub-topics the student should review (may be empty).")
    overall_feedback: str = Field(description="2-3 sentences of encouraging, specific feedback.")
    # Computed deterministically in Python (not by the LLM) and attached afterwards:
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    correct: Optional[int] = None
    total: Optional[int] = None


class ReviewVerdict(BaseModel):
    """Quality check of the Tutor's draft, produced by the Reviewer agent."""

    grounded: bool = Field(description="True if every technical claim is supported by the retrieved passages.")
    answers_question: bool = Field(description="True if the draft actually answers the student's question.")
    score: int = Field(ge=1, le=5, description="Overall quality 1 (poor) - 5 (excellent).")
    issues: list[str] = Field(default_factory=list, description="Concrete problems to fix (empty if none).")

    @model_validator(mode="after")
    def issues_required_when_failing(self):
        if not self.passed and not self.issues:
            self.issues = ["Draft failed review; make it more accurate and better grounded."]
        return self

    @property
    def passed(self) -> bool:
        return self.grounded and self.answers_question and self.score >= 3
