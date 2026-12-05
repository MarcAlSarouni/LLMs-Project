"""
Quantitative evaluation (needs GOOGLE_API_KEY and a built vector DB).

    python -m eval.run_eval                 # all suites
    python -m eval.run_eval --suites router retrieval
    EVAL_DELAY=6 python -m eval.run_eval    # slower, for free-tier rate limits

Suites
  router     : intent accuracy of the Router agent on 25 labelled messages (+ confusion pairs)
  retrieval  : hit@k and MRR of the vector search on 20 queries with known source lectures
  end_to_end : full graph on 8 tutoring questions - reviewer pass rate, revisions, citation
               rate, tool usage and latency
  quiz       : 3 generated quizzes - schema validity and source grounding

Results are written to eval/results.json (read by report/build_report.py).
"""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage

import study_assistant.utils.printing as printing
from study_assistant import config, nodes
from study_assistant.graph import build_graph
from study_assistant.schemas import Quiz, QuizQuestion
from study_assistant.state import State
from study_assistant.tools import get_store
from study_assistant.utils.llms import DEFAULT_MODEL, EMBEDDING_MODEL

HERE = Path(__file__).parent
DELAY = float(os.getenv("EVAL_DELAY", "4"))
printing.VERBOSE = False  # keep the evaluation output short

_DUMMY_QUIZ = Quiz(topic="attention", difficulty="medium", questions=[QuizQuestion(
    question="q", options=["a", "b", "c", "d"], correct_index=0, explanation="e", source="L14, p.1")] * 3)


def eval_router(cases):
    correct, confusions, rows = 0, Counter(), []
    for case in cases:
        state = State(user_message=case["message"], message_history=[HumanMessage(content=case["message"])],
                      active_quiz=_DUMMY_QUIZ if case.get("active_quiz") else None)
        pred = nodes.analyze_message(state)["intent"]
        ok = pred == case["intent"]
        correct += ok
        if not ok:
            confusions[f"{case['intent']}->{pred}"] += 1
        rows.append({"message": case["message"], "expected": case["intent"], "predicted": pred})
        print(f"  [{'OK ' if ok else 'ERR'}] {case['intent']:<12} -> {pred:<12} {case['message'][:60]}")
        time.sleep(DELAY)
    per_class = {}
    for label in {c["intent"] for c in cases}:
        sub = [r for r in rows if r["expected"] == label]
        per_class[label] = sum(r["predicted"] == label for r in sub) / len(sub)
    return {"n": len(cases), "accuracy": correct / len(cases), "per_class_accuracy": per_class,
            "confusions": dict(confusions), "rows": rows}


def eval_retrieval(cases, k=config.RAG_TOP_K):
    store = get_store()
    hits, rr = 0, 0.0
    rows = []
    for case in cases:
        docs = store.similarity_search(case["query"], k=k)
        lectures = [d.metadata.get("lecture") for d in docs]
        rank = next((i + 1 for i, lec in enumerate(lectures) if lec in case["lectures"]), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        rows.append({"query": case["query"], "expected": case["lectures"], "retrieved": lectures, "rank": rank})
        print(f"  rank={rank} expected={case['lectures']} got={lectures}")
        time.sleep(DELAY / 4)
    return {"n": len(cases), "k": k, "hit_at_k": hits / len(cases), "mrr": rr / len(cases), "rows": rows}


def eval_end_to_end(questions):
    graph = build_graph()
    rows = []
    for i, q in enumerate(questions):
        t0 = time.time()
        cfg = {"configurable": {"thread_id": f"eval-{i}"}}
        first_pass = None
        for chunk in graph.stream({"user_message": q}, config=cfg, stream_mode="updates"):
            if "reviewer_agent" in chunk and first_pass is None:
                first_pass = chunk["reviewer_agent"]["review"].passed
        s = graph.get_state(cfg).values
        latency = time.time() - t0
        row = {
            "question": q, "path": s["agent_path"], "latency_s": round(latency, 1),
            "first_review_passed": first_pass, "final_review_passed": s["review"].passed if s["review"] else None,
            "review_score": s["review"].score if s["review"] else None,
            "revisions": s["revision_count"], "tools_used": s["tools_used"],
            "used_rag": "search_vector_db" in s["tools_used"],
            "has_citation": bool(nodes.extract_sources(s["draft_answer"] or "")),
        }
        rows.append(row)
        print(f"  {latency:5.1f}s pass1={first_pass} final={row['final_review_passed']} "
              f"rev={row['revisions']} tools={row['tools_used']} | {q[:50]}")
        time.sleep(DELAY)
    n = len(rows)
    mean = lambda key: sum(float(r[key] or 0) for r in rows) / n  # noqa: E731
    return {
        "n": n,
        "first_pass_rate": mean("first_review_passed"),
        "final_pass_rate": mean("final_review_passed"),
        "avg_review_score": mean("review_score"),
        "avg_revisions": mean("revisions"),
        "rag_usage_rate": mean("used_rag"),
        "citation_rate": mean("has_citation"),
        "avg_tool_calls": sum(len(r["tools_used"]) for r in rows) / n,
        "avg_latency_s": mean("latency_s"),
        "rows": rows,
    }


def eval_quiz(topics=("tokenization", "attention", "sampling")):
    graph = build_graph()
    rows = []
    for i, topic in enumerate(topics):
        cfg = {"configurable": {"thread_id": f"eval-quiz-{i}"}}
        graph.invoke({"user_message": f"Quiz me on {topic}, 3 questions"}, config=cfg)
        s = graph.get_state(cfg).values
        quiz = s.get("active_quiz")
        retrieved = set(s.get("retrieved_sources", []))
        grounded = 0
        if quiz:
            for q in quiz.questions:
                grounded += any(src.replace(" ", "") in q.source.replace(" ", "") for src in retrieved)
        rows.append({"topic": topic, "valid": quiz is not None,
                     "n_questions": len(quiz.questions) if quiz else 0,
                     "grounded_questions": grounded,
                     "answer_positions": [q.correct_index for q in quiz.questions] if quiz else []})
        print(f"  {topic}: valid={quiz is not None} grounded={grounded}/{rows[-1]['n_questions']}")
        time.sleep(DELAY)
    total_q = sum(r["n_questions"] for r in rows) or 1
    return {"n": len(rows), "valid_rate": sum(r["valid"] for r in rows) / len(rows),
            "grounded_question_rate": sum(r["grounded_questions"] for r in rows) / total_q, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", nargs="+", default=["router", "retrieval", "end_to_end", "quiz"])
    args = parser.parse_args()
    cases = json.loads((HERE / "test_cases.json").read_text())
    out_path = HERE / "results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    results["model"] = DEFAULT_MODEL
    results["embedding_model"] = EMBEDDING_MODEL
    if "router" in args.suites:
        print("Router suite"); results["router"] = eval_router(cases["router"])
    if "retrieval" in args.suites:
        print("Retrieval suite"); results["retrieval"] = eval_retrieval(cases["retrieval"])
    if "end_to_end" in args.suites:
        print("End-to-end suite"); results["end_to_end"] = eval_end_to_end(cases["end_to_end"])
        results["end_to_end"]["agent_recursion_limit"] = config.AGENT_RECURSION_LIMIT
    if "quiz" in args.suites:
        print("Quiz suite"); results["quiz"] = eval_quiz()
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print("\nSUMMARY")
    for suite in ("router", "retrieval", "end_to_end", "quiz"):
        if suite in results:
            print(suite, {k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in results[suite].items() if k != "rows"})
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
