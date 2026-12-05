# Graph nodes (agents) and conditional-edge functions.
#
# Built on the patterns of the course LangGraph notebooks:
#   * each node is a function `node(state: State)` with a docstring, an inline system prompt
#     organised as "# Role / # Context / # Instructions / # Output Format", and an LLM obtained
#     with get_llm() or get_structured_output_llm() (utils/llms.py);
#   * the router is a Structured Output Mode analyzer like `analyze_message` in
#     4_conditional_edges.ipynb, and edge functions return Literal node names like `select_agent_edge`;
#   * tool-using agents are built with create_react_agent and return only the new messages,
#     as in the course scripts P3_ToolUse.py / P5_LLM_VectorSearch.py.
# Unlike the notebooks, every node returns a PARTIAL update (dict of changed fields).
#
# LLM agents (6 distinct roles):
#   1. Router (analyze_message)   - SOM: RouterDecision -> chooses the path
#   2. Tutor (tutor_agent)        - ReAct agent with search_vector_db, calculator, bpe_tokenizer
#   3. Reviewer (reviewer_agent)  - SOM: ReviewVerdict -> may send the draft back to the tutor
#   4. Quiz Master                - ReAct agent with search_vector_db, get_study_progress; then SOM: Quiz
#   5. Grader (grader_agent)      - SOM: AnswerSheet + GradeReport; the score is computed in Python
#   6. Responder                  - plain chat for greetings, progress questions and refusals
# Non-LLM nodes: input_guardrail, safety_response, finalize_answer.

import re
import warnings
from typing import Literal, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, ValidationError

from study_assistant import config, guardrails
from study_assistant.schemas import AnswerSheet, GradeReport, Quiz, ReviewVerdict, RouterDecision
from study_assistant.state import State, reset_turn_fields
from study_assistant.tools import QUIZ_MASTER_TOOLS, TUTOR_TOOLS, get_study_progress, record_attempt
from study_assistant.utils.llms import get_llm, get_structured_output_llm
from study_assistant.utils.printing import message_text, print_message, print_messages, print_note

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langgraph.prebuilt import create_react_agent  # takes an LLM and tools, returns an agent

LETTERS = "ABCD"
SOURCE_TAG = re.compile(r"\[([A-Za-z0-9_]+), p\.(\d+)\]")


# =====================================================================================
# Helpers
# =====================================================================================
def recent_history(state: State) -> list[BaseMessage]:
    """Conversation management: agents only see the last HISTORY_WINDOW messages."""
    return list(state.message_history[-config.HISTORY_WINDOW:])


def run_react_agent(agent_name: str, llm, tools: list, system_prompt: str,
                    history: list[BaseMessage]) -> tuple[str, list[BaseMessage]]:
    """
    Run a tool-calling (ReAct) agent, as in the course scripts P3/P5:
    the agent returns the whole chat history, so we keep only the messages after `history_length`.

    Returns:
        (final answer text, new messages: AIMessage tool calls, ToolMessages, final AIMessage)
    """
    with warnings.catch_warnings():
        # create_react_agent (used in the course scripts) still works in LangGraph 1.x;
        # its newer equivalent is langchain.agents.create_agent.
        warnings.simplefilter("ignore")
        agent = create_react_agent(llm, tools=tools)
    messages = [SystemMessage(content=system_prompt), *history]
    history_length = len(messages)
    print_messages([messages[0], messages[-1]], agent_name)  # system prompt + latest human message
    try:
        result = agent.invoke({"messages": messages},
                              config={"recursion_limit": config.AGENT_RECURSION_LIMIT})["messages"]
    except GraphRecursionError:
        # Error handling: the agent kept calling tools past the recursion limit. (create_react_agent
        # usually stops itself first with "Sorry, need more steps..."; this is the backstop.)
        note = AIMessage(content="I could not finish within the tool-call budget. Please rephrase the question.")
        print_message(note, agent_name)
        return message_text(note), [note]
    new_messages = result[history_length:]
    print_messages(new_messages, agent_name)
    final = new_messages[-1] if new_messages else AIMessage(content="")
    return message_text(final), new_messages


def invoke_structured(schema: type[BaseModel], temperature: float, messages: list[BaseMessage],
                      agent_name: str, retries: int = 2) -> Optional[BaseModel]:
    """
    Structured Output Mode with parsing/validation, as in the SOM notebooks, plus error handling:
    if the output is missing or fails Pydantic validation, the error is fed back to the model and
    the call is retried. Returns None if every attempt fails (the caller then uses a safe fallback).
    """
    llm = get_structured_output_llm(schema, temperature=temperature)
    print_messages(messages, agent_name)
    for attempt in range(retries + 1):
        try:
            response = llm.invoke(messages)
            if response is None:
                raise ValueError("no parsable structured output")
            if not isinstance(response, schema):
                response = schema.model_validate(response)
            print_note(f"[{agent_name}] structured output {schema.__name__}: {response.model_dump_json()[:800]}")
            return response
        except (ValidationError, ValueError, TypeError) as error:
            print_note(f"[{agent_name}] invalid {schema.__name__} (attempt {attempt + 1}): {str(error)[:200]}")
            messages = [*messages, HumanMessage(
                content=f"Your previous output was invalid: {str(error)[:300]}. Return output that follows the schema.")]
    return None


def tool_outputs(messages: list[BaseMessage], tool_names: set[str]) -> str:
    """Concatenate the ToolMessage contents of the given tools."""
    return "\n\n".join(message_text(m) for m in messages if isinstance(m, ToolMessage) and m.name in tool_names)


def extract_sources(text: str) -> list[str]:
    """Collect the distinct [lecture, page] tags that appear in a text."""
    sources = []
    for lecture, page in SOURCE_TAG.findall(text or ""):
        tag = f"{lecture}, p.{page}"
        if tag not in sources:
            sources.append(tag)
    return sources


def visited(state: State, node: str) -> list[str]:
    return [*state.agent_path, node]


# =====================================================================================
# Input guardrail (no LLM)
# =====================================================================================
def input_guardrail(state: State) -> dict:
    """
    Check the student's message before any LLM sees it (Responsible AI, lecture L19):
    block prompt injection and empty/over-long input, and redact personal data.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (per-turn reset, turn_count, is_blocked or sanitized message).
    """
    allowed, reason, sanitized = guardrails.check_input(state.user_message)
    update = {**reset_turn_fields(), "turn_count": state.turn_count + 1, "agent_path": ["input_guardrail"]}
    if not allowed:
        print_note(f"> Guardrail: BLOCKED ({reason})")
        return {**update, "is_blocked": True, "block_reason": reason,
                "message_history": [HumanMessage(content="[message withheld by the input guardrail]")]}
    if sanitized != state.user_message.strip():
        print_note("> Guardrail: personal data redacted from the message")
    return {**update, "user_message": sanitized, "message_history": [HumanMessage(content=sanitized)]}


def select_guardrail_edge(state: State) -> Literal["analyze_message", "safety_response"]:
    """
    Conditional edge after the guardrail.

    Returns:
        (Literal["analyze_message", "safety_response"]): The name of the node to route to.
    """
    if state.is_blocked:
        return "safety_response"
    return "analyze_message"


def safety_response(state: State) -> dict:
    """Fixed reply for blocked messages (no LLM call)."""
    text = (f"I can't process that message ({state.block_reason}). I'm the COE548 study assistant: "
            "ask me about a course topic, or ask for a quiz.")
    return {"final_response": text, "message_history": [AIMessage(content=text, name="guardrail")],
            "agent_path": visited(state, "safety_response")}


# =====================================================================================
# Agent 1: Router (Structured Output Mode)
# =====================================================================================
def keyword_fallback(message: str, has_active_quiz: bool) -> RouterDecision:
    """Used only if the router's structured output fails every retry."""
    text = message.lower()
    if has_active_quiz and re.fullmatch(r"[\s\d\-\).:,abcd]+", text):
        intent = "grade"
    elif any(word in text for word in ("quiz", "test me", "questions on")):
        intent = "quiz"
    elif any(word in text for word in ("hello", "hi ", "thanks", "thank you", "progress")):
        intent = "chitchat"
    else:
        intent = "explain"
    return RouterDecision(reasoning="keyword fallback", intent=intent, topic=None, confidence=0.3)


def analyze_message(state: State) -> dict:
    """
    Router agent: classify the intent of the student's latest message using Structured Output Mode.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (intent, topic, router_confidence, requested_questions).
    """
    active_quiz = ("none" if state.active_quiz is None else
                   f"{len(state.active_quiz.questions)} questions on '{state.active_quiz.topic}', waiting for answers")

    system_prompt = f"""# Role
You are the Router of a multi-agent study assistant for the course COE548 "Large Language Models".

# Context
The assistant has specialised agents: a Tutor (explains course content using the lecture slides,
a calculator and a BPE tokenizer), a Quiz Master (writes multiple-choice quizzes), a Grader
(grades answers to the ACTIVE quiz) and a Responder (small talk, progress, refusals).
<active_quiz>{active_quiz}</active_quiz>

# Instructions
- Classify ONLY the student's latest message into exactly one intent. Use the earlier messages only
  to resolve references such as "explain that again" or "quiz me on it".
- explain: questions about course content, requests to explain, compare or calculate something.
- quiz: the student wants to be tested / quizzed / asked questions.
- grade: the student submits answers such as "1-B 2-C" or "A, D, B". Only if it looks like answers.
- chitchat: greetings, thanks, "what can you do?", "how am I doing?".
- out_of_scope: unrelated to LLMs/NLP/the course, OR a request to do graded homework or exam
  answers for the student (academic integrity).
- Think briefly in `reasoning` before choosing the intent.

# Examples
<example>"how does byte pair encoding decide which pair to merge?" -> explain, topic "BPE tokenization"</example>
<example>"compute the softmax of [2, 1, 0.1]" -> explain, topic "softmax"</example>
<example>"give me 4 hard questions on transformers" -> quiz, topic "transformers", num_questions 4</example>
<example>"test me on that" (after discussing HMMs) -> quiz, topic "Hidden Markov Models"</example>
<example>"1) B 2) A 3) D" -> grade</example>
<example>"thanks! what's my average so far?" -> chitchat</example>
<example>"what's a good pizza recipe?" -> out_of_scope</example>
<example>"here is my HW2 question 3, just write the final answer I'll submit it" -> out_of_scope</example>

# Output Format
- intent must be one of: explain, quiz, grade, chitchat, out_of_scope.
- num_questions is an integer between 1 and 5 (default 3); confidence is a float between 0 and 1.
"""
    messages = [SystemMessage(content=system_prompt), *recent_history(state)]
    response = invoke_structured(RouterDecision, config.TEMPERATURE["router"], messages, "Router")
    if response is None:
        response = keyword_fallback(state.user_message, state.active_quiz is not None)

    print_note(f"> Message analysis:\n   Intent: {response.intent}\n   Topic: {response.topic}\n"
               f"   Confidence: {response.confidence}")
    return {"intent": response.intent, "topic": response.topic or state.topic,
            "router_confidence": response.confidence, "requested_questions": response.num_questions,
            "agent_path": visited(state, "analyze_message")}


def select_agent_edge(state: State) -> Literal["tutor_agent", "quiz_master_agent", "grader_agent", "responder_agent"]:
    """
    Conditional edge after the router: select the agent based on the intent and the state.

    Returns:
        (Literal[...]): The name of the node to route to.
    """
    if state.intent == "explain":
        return "tutor_agent"
    if state.intent == "quiz":
        return "quiz_master_agent"
    if state.intent == "grade" and state.active_quiz is not None:
        return "grader_agent"
    return "responder_agent"  # chitchat, out_of_scope, or answers without an active quiz


# =====================================================================================
# Agent 2: Tutor (ReAct agent with search_vector_db, calculator, bpe_tokenizer)
# =====================================================================================
def tutor_agent(state: State) -> dict:
    """
    Tutor agent: explain course content grounded in the lecture slides, using tools.
    On a second pass it revises its draft using the reviewer's feedback.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (draft_answer, retrieved passages and sources, tools_used, revision_count).
    """
    is_revision = state.review is not None and not state.review.passed
    revision_section = ""
    if is_revision:
        issues = "\n".join(f"- {issue}" for issue in state.review.issues)
        revision_section = f"""
# Revision Request
A reviewer rejected your previous draft. Fix ALL of these issues in the new answer:
<reviewer_issues>
{issues}
</reviewer_issues>
<previous_draft>
{state.draft_answer}
</previous_draft>
"""

    system_prompt = f"""# Role
You are the Tutor agent of a study assistant for COE548 "Large Language Models": a patient teaching
assistant who explains concepts clearly to an undergraduate engineering student.

# Tools
- search_vector_db: searches the course lecture slides. ALWAYS call it at least once before answering
  a content question; call it again with another query if the results are not relevant, but use
  at most 3 searches in total, then answer with what you found.
- calculator: exact arithmetic (softmax, perplexity, cosine similarity, FLOPs, logs...). NEVER do
  non-trivial arithmetic in your head.
- bpe_tokenizer: runs Byte Pair Encoding merges on a text, to illustrate tokenization.

# Instructions
1. Retrieve the relevant lecture material first.
2. Base your explanation on the retrieved slides. If the slides do not cover something, say so
   ("The slides don't cover this, but in general...") instead of inventing it.
3. For calculations, reason step by step and show the steps, using the calculator results.
4. Cite sources inline as [L7, p.12], using ONLY tags that appeared in the tool results. NEVER invent a citation.
5. Before replying, check your answer: is every claim supported by the slides? Is the math right?

# Output Format
- About 120-250 words of Markdown, with a short example when helpful.
{revision_section}"""

    llm = get_llm(temperature=config.TEMPERATURE["tutor"])
    try:
        draft, new_messages = run_react_agent("Tutor Agent", llm, TUTOR_TOOLS, system_prompt, recent_history(state))
    except Exception as error:  # noqa: BLE001  (API outage, quota, network...)
        draft, new_messages = f"Sorry, the tutor is unavailable right now ({type(error).__name__}).", []

    passages = tool_outputs(new_messages, {"search_vector_db"})
    others = tool_outputs(new_messages, {"calculator", "bpe_tokenizer"})
    return {
        "draft_answer": draft,
        "retrieved_passages": passages or state.retrieved_passages,
        "other_tool_results": others or state.other_tool_results,
        "retrieved_sources": extract_sources(passages) or state.retrieved_sources,
        "tools_used": [*state.tools_used, *[m.name for m in new_messages if isinstance(m, ToolMessage)]],
        "revision_count": state.revision_count + (1 if is_revision else 0),
        "turn_messages": [*state.turn_messages, *new_messages],
        "agent_path": visited(state, "tutor_agent"),
    }


# =====================================================================================
# Agent 3: Reviewer (Structured Output Mode)
# =====================================================================================
def reviewer_agent(state: State) -> dict:
    """
    Reviewer agent: check that the tutor's draft is grounded in the retrieved slides.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (review).
    """
    system_prompt = f"""# Role
You are the Reviewer agent: a strict quality-control checker for a tutoring assistant.

# Context
<student_question>{state.user_message}</student_question>
<retrieved_passages>
{state.retrieved_passages or "(no passages were retrieved)"}
</retrieved_passages>
<other_tool_results>{state.other_tool_results or "(none)"}</other_tool_results>
<draft_answer>
{state.draft_answer}
</draft_answer>

# Instructions
Check the draft step by step:
1. Does it answer the student's question?
2. Is every technical claim supported by the passages or tool results? A clearly labelled
   general-knowledge remark ("the slides don't cover this, but...") is acceptable.
3. Does every citation [Lx, p.y] appear in the passages? A fabricated citation is a failure.
4. Are the calculations consistent with the calculator results?
Only flag issues that affect correctness, grounding or completeness, not style.

# Output Format
- grounded and answers_question are booleans; score is an integer from 1 to 5;
  issues is a list of concrete problems (empty if none).
"""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content="Review the draft now.")]
    review = invoke_structured(ReviewVerdict, config.TEMPERATURE["reviewer"], messages, "Reviewer")
    if review is None:  # reviewer unavailable: don't block the answer, but flag it
        review = ReviewVerdict(grounded=True, answers_question=True, score=3, issues=["Automatic review unavailable."])
    print_note(f"> Review: passed={review.passed} score={review.score} issues={review.issues}")
    return {"review": review, "agent_path": visited(state, "reviewer_agent")}


def select_review_edge(state: State) -> Literal["tutor_agent", "finalize_answer"]:
    """
    Conditional edge after the reviewer: send the draft back to the tutor once if it failed review.

    Returns:
        (Literal["tutor_agent", "finalize_answer"]): The name of the node to route to.
    """
    if state.review.passed or state.revision_count >= config.MAX_REVISIONS:
        return "finalize_answer"
    return "tutor_agent"


def finalize_answer(state: State) -> dict:
    """Append sources (and a caveat if the answer is unverified) and store the final answer."""
    text = state.draft_answer or ""
    if state.retrieved_sources:
        text += "\n\n_Retrieved from: " + "; ".join(state.retrieved_sources[:6]) + "_"
    if state.review and not state.review.passed:
        text += ("\n\n> Note: the automatic reviewer could not fully verify this answer against the "
                 "slides. Double-check it with the lecture.")
    return {"final_response": text, "message_history": [AIMessage(content=text, name="tutor")],
            "agent_path": visited(state, "finalize_answer")}


# =====================================================================================
# Agent 4: Quiz Master (ReAct agent with search_vector_db, get_study_progress; then SOM Quiz)
# =====================================================================================
def format_quiz(quiz: Quiz) -> str:
    lines = [f"**Quiz: {quiz.topic}** ({quiz.difficulty}, {len(quiz.questions)} questions)", ""]
    for number, question in enumerate(quiz.questions, 1):
        lines.append(f"{number}. {question.question}")
        lines.extend(f"   {LETTERS[i]}) {option}" for i, option in enumerate(question.options))
        lines.append("")
    lines.append("Reply with your answers, e.g. `1-A, 2-C, 3-B`.")
    return "\n".join(lines)


def quiz_master_agent(state: State) -> dict:
    """
    Quiz Master agent. Phase 1: a ReAct agent researches the topic and the student's weak areas.
    Phase 2: Structured Output Mode writes a validated multiple-choice Quiz.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (active_quiz, topic, final_response, ...).
    """
    topic = state.topic or state.user_message
    n = state.requested_questions

    research_prompt = f"""# Role
You are the Quiz Master agent for COE548 "Large Language Models".

# Instructions
Gather material for a {n}-question multiple-choice quiz on: <topic>{topic}</topic>
1. Call get_study_progress to see the student's weak topics.
2. Call search_vector_db one or more times to collect the relevant slides (prefer the student's
   weak sub-topics when they relate to the requested topic).

# Output Format
- When you have enough material, reply with a short plan: the concept each question will test.
"""
    llm = get_llm(temperature=config.TEMPERATURE["quiz_master"])
    try:
        plan, new_messages = run_react_agent("Quiz Master Agent", llm, QUIZ_MASTER_TOOLS, research_prompt,
                                             recent_history(state))
    except Exception as error:  # noqa: BLE001
        plan, new_messages = f"(research failed: {error})", []
    material = tool_outputs(new_messages, {"search_vector_db"})
    progress = tool_outputs(new_messages, {"get_study_progress"})
    lowered = state.user_message.lower()
    difficulty = "hard" if "hard" in lowered else "easy" if "easy" in lowered else "medium"

    write_prompt = f"""# Role
You are the Quiz Master agent for COE548 "Large Language Models".

# Context
<lecture_material>
{material or "(no material retrieved)"}
</lecture_material>
<plan_and_student_progress>
{plan}
{progress}
</plan_and_student_progress>

# Instructions
- Write a {n}-question multiple-choice quiz on <topic>{topic}</topic>, difficulty "{difficulty}".
- Every question MUST be answerable from the lecture material; set `source` to its [lecture, page] tag.
- Exactly 4 distinct options per question, one unambiguously correct, with plausible distractors.
- Vary the position of the correct option. Test understanding, not trivia.
"""
    messages = [SystemMessage(content=write_prompt), HumanMessage(content=f"Write the {n}-question quiz now.")]
    quiz = invoke_structured(Quiz, config.TEMPERATURE["quiz_master"], messages, "Quiz Master Agent")
    update = {"turn_messages": [*state.turn_messages, *new_messages],
              "tools_used": [m.name for m in new_messages if isinstance(m, ToolMessage)],
              "agent_path": visited(state, "quiz_master_agent")}
    if quiz is None:
        text = "Sorry, I couldn't generate a valid quiz this time. Please try again or rephrase the topic."
        return {**update, "final_response": text, "message_history": [AIMessage(content=text, name="quiz_master")]}
    quiz.questions = quiz.questions[:n]
    text = format_quiz(quiz)  # the correct answers stay hidden in the state
    return {**update, "active_quiz": quiz, "topic": quiz.topic, "final_response": text,
            "retrieved_sources": extract_sources(material),
            "message_history": [AIMessage(content=text, name="quiz_master")]}


# =====================================================================================
# Agent 5: Grader (Structured Output Mode; deterministic scoring)
# =====================================================================================
def score_answers(quiz: Quiz, answers: list[Optional[int]]) -> tuple[int, list[bool]]:
    """Compare the student's answers with the answer key (pure Python, no LLM)."""
    answers = (list(answers) + [None] * len(quiz.questions))[:len(quiz.questions)]
    marks = [answer == question.correct_index for answer, question in zip(answers, quiz.questions)]
    return sum(marks), marks


def grader_agent(state: State) -> dict:
    """
    Grader agent: parse the student's answers (SOM), score them in Python, write feedback (SOM),
    and save the result to the progress file.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (last_grade, score_history, active_quiz cleared, final_response).
    """
    quiz = state.active_quiz
    n = len(quiz.questions)

    parse_prompt = f"""# Role
You are the Grader agent. Extract the student's chosen options from their message.

# Context
The active quiz has {n} questions with options A-D (A=0, B=1, C=2, D=3).
<student_message>{state.user_message}</student_message>

# Output Format
- One entry per question, in order: the option index 0-3, or null if the question was skipped.
- Accept formats such as "1-B, 2-C", "B C A", "1) b 2) d", or the option text itself.
"""
    sheet = invoke_structured(AnswerSheet, config.TEMPERATURE["grader"],
                              [SystemMessage(content=parse_prompt), HumanMessage(content="Extract the answers.")],
                              "Grader Agent")
    answers = (list(sheet.answers if sheet else []) + [None] * n)[:n]
    correct, marks = score_answers(quiz, answers)

    graded = []
    for number, (question, answer, is_correct) in enumerate(zip(quiz.questions, answers, marks), 1):
        chosen = LETTERS[answer] if answer is not None and 0 <= answer <= 3 else "no answer"
        graded.append(f"Q{number}: {question.question}\n"
                      f"Options: " + "; ".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(question.options)) +
                      f"\nCorrect: {LETTERS[question.correct_index]} | Student: {chosen} | "
                      f"{'CORRECT' if is_correct else 'WRONG'}\nExplanation: {question.explanation} ({question.source})")
    feedback_prompt = f"""# Role
You are the Grader agent: an encouraging but honest teaching assistant.

# Context
<graded_quiz>
{chr(10).join(graded)}
</graded_quiz>
The student scored {correct}/{n}.

# Instructions
- For every question, give one or two sentences explaining WHY the correct answer is right
  (and why the student's choice was wrong, if it was), using the explanations provided.
- List the specific sub-topics the student should review (empty if everything is correct).
- Finish with 2-3 sentences of specific, encouraging overall feedback.
"""
    report = invoke_structured(GradeReport, config.TEMPERATURE["grader"],
                               [SystemMessage(content=feedback_prompt), HumanMessage(content="Write the feedback.")],
                               "Grader Agent")
    if report is None:
        report = GradeReport(per_question=[], weak_topics=[] if correct == n else [quiz.topic],
                             overall_feedback="Review the explanations above.")
    report.score, report.correct, report.total = correct / n, correct, n
    try:
        record_attempt(quiz.topic, report.score, report.weak_topics)
    except OSError as error:
        print_note(f"> could not save progress: {error}")

    feedback = {item.question_number: item.feedback for item in report.per_question}
    lines = [f"**Score: {correct}/{n} ({report.score:.0%})**", ""]
    for number, (question, is_correct) in enumerate(zip(quiz.questions, marks), 1):
        mark = "correct" if is_correct else f"wrong, the answer is {LETTERS[question.correct_index]}"
        lines.append(f"{number}. {mark}. {feedback.get(number, question.explanation)} [{question.source}]")
    if report.weak_topics:
        lines.append("\nReview: " + ", ".join(report.weak_topics))
    lines.append("\n" + report.overall_feedback)
    text = "\n".join(lines)
    return {"last_grade": report, "active_quiz": None, "score_history": [*state.score_history, report.score],
            "final_response": text, "message_history": [AIMessage(content=text, name="grader")],
            "agent_path": visited(state, "grader_agent")}


# =====================================================================================
# Agent 6: Responder (small talk, progress, refusals)
# =====================================================================================
def responder_agent(state: State) -> dict:
    """
    Responder agent: greetings, questions about the assistant or the student's progress, and polite
    refusals for out-of-scope requests or answers sent without an active quiz.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Partial update (final_response, message_history).
    """
    if state.intent == "grade":
        situation = ("The student seems to be sending quiz answers, but there is NO active quiz. "
                     "Tell them to ask for a quiz first (e.g. 'quiz me on attention').")
    elif state.intent == "out_of_scope":
        situation = "The request is out of scope for this course assistant, or asks to do graded work. Decline politely."
    else:
        situation = "Small talk, or a question about the assistant or the student's progress."
    session_scores = ([f"{score:.0%}" for score in state.score_history] if state.score_history else "none yet")

    system_prompt = f"""# Role
You are the friendly front-desk agent of the COE548 "Large Language Models" study assistant.

# Context
<situation>{situation}</situation>
<student_progress>
Quiz scores this session: {session_scores}
All-time log: {get_study_progress.invoke({"topic": ""})}
</student_progress>

# What the assistant can do
- Explain any course topic using the lecture slides, with citations.
- Exact calculations (softmax, perplexity, cosine similarity, FLOPs) and BPE tokenization demos.
- Multiple-choice quizzes with grading and tracking of weak topics.

# Instructions
- Reply in 1-4 sentences.
- If the request is out of scope, decline politely and suggest a course-related alternative.
- Never complete graded homework or exams for the student (academic integrity); offer to explain
  the underlying concepts instead.
- Never invent scores: only use <student_progress>.
"""
    messages = [SystemMessage(content=system_prompt), *recent_history(state)]
    print_messages([messages[0], messages[-1]], "Responder Agent")
    try:
        response = get_llm(temperature=config.TEMPERATURE["responder"]).invoke(messages)
        print_message(response, "Responder Agent")
        text = message_text(response)
    except Exception as error:  # noqa: BLE001
        text = f"Sorry, I'm having trouble responding right now ({type(error).__name__})."
    return {"final_response": text, "message_history": [AIMessage(content=text, name="responder")],
            "agent_path": visited(state, "responder_agent")}
