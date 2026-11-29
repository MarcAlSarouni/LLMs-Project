# Tools available to the agents.
# Pattern from the course scripts P3_ToolUse.py and P5_LLM_VectorSearch.py: a Python function
# decorated with @tool; the docstring and type hints tell the LLM what the tool does and how to
# call it; the tool returns a string, which ends up in a ToolMessage that the LLM reads.
#
# | Tool               | Kind                            | Used by             |
# |--------------------|---------------------------------|---------------------|
# | search_vector_db   | Vectorized RAG (adapted from P5) | Tutor, Quiz Master  |
# | calculator         | Custom (team-built)             | Tutor               |
# | bpe_tokenizer      | Custom (team-built)             | Tutor               |
# | get_study_progress | Custom (team-built)             | Quiz Master         |
#
# Every tool catches its own errors and returns an "ERROR: ..." string instead of raising, so a bad
# tool call never crashes the graph: the LLM reads the error and can try again.

import ast
import json
import math
import operator
from collections import Counter
from datetime import datetime

from langchain.tools import tool  # Decorator that converts a Python function into a tool

from study_assistant import config

# ---------------------------------------------------------------------------
# 1. Vectorized RAG over the course lectures (adapted from search_vector_db in P5)
# ---------------------------------------------------------------------------
_vector_store = None


def get_store():
    """Connect to the persistent Chroma database once and reuse the connection."""
    global _vector_store
    if _vector_store is None:
        from study_assistant.vector_db_init import get_vector_store

        _vector_store = get_vector_store()
        if _vector_store._collection.count() == 0:
            raise RuntimeError("The vector database is empty. Run: python -m study_assistant.vector_db_init")
    return _vector_store


def set_vector_store(store) -> None:
    """Inject a vector store (used by the tests with fake embeddings)."""
    global _vector_store
    _vector_store = store


@tool
def search_vector_db(query: str) -> str:
    """
    Search the vector database of COE548 (Large Language Models) lecture slides for passages
    similar to the query. Use it for ANY question about course content (tokenization, embeddings,
    POS tagging/HMMs, n-grams, neural networks, RNN/LSTM, attention, transformers, sampling,
    prompting, training phases, scaling laws, AI ethics...).

    Args:
        query (str): A short, specific search query, e.g. "byte pair encoding merge step".

    Returns:
        str: The most similar slides, each tagged with [lecture, page] and its cosine similarity.
    """
    try:
        # Perform similarity search and get the top-k results with their relevance scores
        results = get_store().similarity_search_with_relevance_scores(query, k=config.RAG_TOP_K)
    except Exception as error:  # noqa: BLE001
        return f"ERROR: lecture search failed ({error})."
    if not results:
        return "No relevant lecture passages found."
    # Combine all document contents into a single string, tagged for citations
    blocks = []
    for doc, score in results:
        text = " ".join(doc.page_content.split())
        blocks.append(f"[{doc.metadata.get('lecture', '?')}, p.{doc.metadata.get('page', '?')}] "
                      f"(similarity={score:.2f})\n{text}")
    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 2. Safe scientific calculator (custom)
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _softmax(*xs):
    xs = _flatten(xs)
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [round(e / s, 6) for e in exps]


def _flatten(xs):
    out = []
    for x in xs:
        out.extend(_flatten(x) if isinstance(x, (list, tuple)) else [x])
    return out


def _dot(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _cosine(a, b):
    return _dot(a, b) / (_norm(a) * _norm(b))


def _perplexity(*probs):
    """Perplexity of a sequence given per-token probabilities (lecture L8)."""
    probs = _flatten(probs)
    return math.exp(-sum(math.log(p) for p in probs) / len(probs))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


_FUNCS = {
    "sqrt": math.sqrt, "log": math.log, "log2": math.log2, "log10": math.log10,
    "exp": math.exp, "sin": math.sin, "cos": math.cos, "tanh": math.tanh,
    "abs": abs, "round": round, "min": min, "max": max, "sum": lambda *x: sum(_flatten(x)),
    "sigmoid": _sigmoid, "relu": lambda x: max(0.0, x), "softmax": _softmax,
    "dot": _dot, "norm": _norm, "cosine_similarity": _cosine, "perplexity": _perplexity,
    "comb": math.comb, "factorial": math.factorial,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(e) for e in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


def safe_eval(expression: str):
    """Evaluate a math expression WITHOUT eval(): only whitelisted AST nodes are executed."""
    if len(expression) > 500:
        raise ValueError("expression too long")
    return _eval_node(ast.parse(expression, mode="eval"))


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a numeric expression exactly. Use it instead of doing arithmetic in your head.
    Supports + - * / ** % //, parentheses, lists [..], constants pi and e, and functions:
    sqrt, log (natural), log2, log10, exp, sin, cos, tanh, sigmoid, relu, abs, round, min, max,
    sum, softmax([..]), dot([..],[..]), norm([..]), cosine_similarity([..],[..]),
    perplexity([p1, p2, ...]), comb(n,k), factorial(n).

    Examples: "softmax([2.0, 1.0, 0.1])", "6 * 70e9 * 1.4e12", "perplexity([0.25, 0.5, 0.1])",
    "cosine_similarity([1,2,3],[2,4,5])", "-log2(0.125)".

    Args:
        expression (str): The expression to evaluate.

    Returns:
        str: The result, or an error message.
    """
    try:
        result = safe_eval(expression)
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: could not evaluate '{expression}': {exc}"
    if isinstance(result, float):
        result = float(f"{result:.10g}")
    return f"{expression} = {result}"


# ---------------------------------------------------------------------------
# 3. Byte Pair Encoding tokenizer (custom; algorithm from lecture L4 / in-class notebook)
# ---------------------------------------------------------------------------
def _pair_frequencies(tokenized_corpus):
    pair_freqs = Counter()
    for word in tokenized_corpus:
        for i in range(len(word) - 1):
            pair_freqs[(word[i], word[i + 1])] += 1
    return pair_freqs


def _merge_pair(tokenized_corpus, best_pair):
    merged = []
    for word in tokenized_corpus:
        new_word, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                new_word.append("".join(best_pair))
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        merged.append(new_word)
    return merged


def run_bpe(text: str, num_merges: int):
    """Learn `num_merges` BPE merges on `text`; return (merges, tokenized corpus, vocab)."""
    corpus = [list(w) + ["_"] for w in text.lower().split()]  # '_' marks end of word
    merges = []
    for _ in range(num_merges):
        freqs = _pair_frequencies(corpus)
        if not freqs:
            break
        # Same rule as the in-class notebook: max(pair_freqs, key=pair_freqs.get), so ties go to
        # the pair seen first in the corpus.
        best_pair = max(freqs, key=freqs.get)
        count = freqs[best_pair]
        if count < 2:  # no pair repeats -> nothing useful left to merge
            break
        corpus = _merge_pair(corpus, best_pair)
        merges.append((best_pair, count))
    vocab = sorted({tok for word in corpus for tok in word})
    return merges, corpus, vocab


@tool
def bpe_tokenizer(text: str, num_merges: int = 10) -> str:
    """
    Run the Byte Pair Encoding (BPE) algorithm from lecture L4 on a text and show each merge step.
    Use it when the student asks how BPE / subword tokenization works on a concrete example.

    Args:
        text (str): Training text (a sentence or a few words; max 2000 characters).
        num_merges (int): Number of merge steps to perform (1-50). Default 10.

    Returns:
        str: The merge sequence with pair frequencies, the final tokenization and vocabulary.
    """
    try:
        if not text.strip():
            return "ERROR: text is empty."
        text = text[:2000]
        num_merges = max(1, min(int(num_merges), 50))
        merges, corpus, vocab = run_bpe(text, num_merges)
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: BPE failed ({exc})"
    lines = [f"Initial symbols: characters of each word + end-of-word marker '_'"]
    for i, ((a, b), c) in enumerate(merges, 1):
        lines.append(f"Merge {i}: ('{a}', '{b}') -> '{a}{b}'  (frequency {c})")
    if len(merges) < num_merges:
        lines.append(f"Stopped after {len(merges)} merges: no remaining pair occurs more than once.")
    lines.append("Final tokens: " + " | ".join(" ".join(w) for w in corpus))
    lines.append(f"Vocabulary ({len(vocab)}): {vocab}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Student progress tracker (custom; persistent JSON file)
# ---------------------------------------------------------------------------
def load_progress() -> dict:
    try:
        return json.loads(config.PROGRESS_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"attempts": []}


def record_attempt(topic: str, score: float, weak_topics: list[str]) -> None:
    """Called by the grader node (not an LLM tool) to append a graded quiz to the log."""
    data = load_progress()
    data["attempts"].append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "topic": topic,
        "score": round(score, 3),
        "weak_topics": weak_topics,
    })
    config.PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.PROGRESS_FILE.write_text(json.dumps(data, indent=2))


@tool
def get_study_progress(topic: str = "") -> str:
    """
    Read the student's past quiz results (scores and weak sub-topics). Use it before writing a
    quiz so the questions target the student's weak areas.

    Args:
        topic (str): Optional filter; only attempts whose topic contains this text. "" = all.

    Returns:
        str: A summary of past attempts, average score and the most frequent weak topics.
    """
    attempts = load_progress()["attempts"]
    if topic:
        attempts = [a for a in attempts if topic.lower() in a["topic"].lower()]
    if not attempts:
        return "No previous quiz attempts recorded" + (f" for '{topic}'." if topic else ".")
    avg = sum(a["score"] for a in attempts) / len(attempts)
    weak = Counter(w for a in attempts for w in a["weak_topics"]).most_common(5)
    recent = "\n".join(
        f"- {a['timestamp']} | {a['topic']} | score {a['score']:.0%}" for a in attempts[-5:]
    )
    weak_str = ", ".join(f"{w} (x{n})" for w, n in weak) or "none"
    return (f"{len(attempts)} attempt(s), average score {avg:.0%}.\n"
            f"Most frequent weak topics: {weak_str}\nRecent attempts:\n{recent}")


# Toolsets: overlapping but not identical
TUTOR_TOOLS = [search_vector_db, calculator, bpe_tokenizer]
QUIZ_MASTER_TOOLS = [search_vector_db, get_study_progress]
