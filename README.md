# COE548 Study Assistant: a Multi-Agent LLM System (LangChain + LangGraph)

This is a multi-agent tutor for the course COE548 *Large Language Models*. It can:

* answer questions about the course with retrieval-augmented generation (RAG) over the lecture slides;
* do exact calculations and show BPE tokenization step by step;
* write multiple-choice quizzes and grade them;
* remember the student's weak topics.

It is built on the examples in the course repository
[samer-saabjr/COE549](https://github.com/samer-saabjr/COE549). The section
[How the course resources were used](#how-the-course-resources-were-used) lists what was adapted and what is new.

## Quick start (submission ZIP)

The submission ZIP already contains the vector database (`vector_db/`) and the lecture PDFs, so there is nothing to build. You only need Python 3.11 and a Gemini API key.

The GitHub repository does **not** contain these two folders: the slides are course material, so they are git-ignored. If you cloned the repository instead of using the ZIP, follow [Data](#data) first to add the PDFs and build the vector database.

Mac / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.template .env
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e .
copy .env.template .env
```

Then open `.env`, set `GOOGLE_API_KEY=...` (see [API Key Setup](#api-key-setup)) and run:

```bash
python -m pytest -q      # offline tests, no key needed
python main.py           # terminal chat
```

If something fails, see [Troubleshooting](#troubleshooting).

## Architecture

```
input_guardrail --(select_guardrail_edge)--> safety_response --> END
      |
      +--> analyze_message --(select_agent_edge)--> tutor_agent --> reviewer_agent --(select_review_edge)--> finalize_answer --> END
                  |                                     ^________________(revise once)_______________|
                  |--> quiz_master_agent --> END
                  |--> grader_agent -------> END
                  +--> responder_agent ----> END
```

`python main.py` prints this graph with `graph.get_graph().draw_ascii()`.

| Agent (LLM) | Node | Responsibility | Tools / output |
|---|---|---|---|
| Router | `analyze_message` | Classifies the intent of each message, which picks the path | Structured Output: `RouterDecision` |
| Tutor | `tutor_agent` | Explains course content, grounded in the slides | `create_react_agent` with `search_vector_db` (RAG), `calculator`, `bpe_tokenizer` |
| Reviewer | `reviewer_agent` | Checks the tutor's draft for grounding and sends it back once if it fails | Structured Output: `ReviewVerdict` |
| Quiz Master | `quiz_master_agent` | Researches the topic and the student's weak areas, then writes a quiz | `create_react_agent` with `search_vector_db`, `get_study_progress`, then Structured Output: `Quiz` |
| Grader | `grader_agent` | Parses the answers, scores them in Python and writes feedback | Structured Output: `AnswerSheet`, `GradeReport` |
| Responder | `responder_agent` | Handles greetings, progress questions and polite refusals | none |

How the guideline requirements are met:

* **Graph:** 9 nodes in total, 6 of them LLM agents, plus 3 conditional edges. The agents coordinate only through the shared state.
* **Tools:**
  * Vectorized RAG: Chroma with Gemini embeddings and cosine similarity.
  * 3 custom tools: a safe calculator, a BPE tokenizer, and a study-progress tracker.
  * The Tutor and the Quiz Master have different toolsets.
* **State:** a Pydantic `State` with str, int, float, bool, list, nested-model and message fields, and `Optional` fields where a value only exists after an agent runs. Every node returns a partial update. `MemorySaver` saves a checkpoint per `thread_id`.
* **Structured Output Mode:** 5 Pydantic schemas with `Literal` types, `ge`/`le` bounds and validators. Invalid outputs are retried, then replaced by a safe fallback.
* **Message inspection:** the terminal prints every `SystemMessage`, `HumanMessage`, `AIMessage` (tool call vs. response) and `ToolMessage`, with tool names, arguments, `tool_call_id`s and results.
* **Safeguards:**
  * an input guardrail that blocks prompt injection, caps message length and redacts personal data;
  * an academic-integrity refusal for graded work;
  * a grounding reviewer;
  * bounded tool loops and revision loops;
  * error handling for API failures.

## Project layout (same structure as the course repository)

```
src/study_assistant/
  utils/llms.py       get_llm, get_structured_output_llm, get_embeddings   (from the course utils/llms.py)
  utils/printing.py   message-type printing                                (from P3 / P5 / P7)
  vector_db_init.py   PDFs -> embeddings -> Chroma                         (from P4_VectorDBInit.py)
  tools.py            search_vector_db (from P5) + custom tools
  schemas.py          Pydantic Structured Output schemas                   (from the SOM notebooks)
  state.py            Pydantic graph state                                 (from the LangGraph notebooks)
  nodes.py            agents + conditional-edge functions                  (from 4_conditional_edges.ipynb)
  graph.py            StateGraph + MemorySaver
  guardrails.py       input safeguards
  config.py           paths and settings (overridable in .env)
main.py               terminal chat loop (/state, /history, /thread, /graph)
streamlit_app.py      web chat with tool-call boxes and a state sidebar     (from P6 / P7)
demo.py               scripted run through every execution path (for the demo video)
demo1.py / demo2.py   the same demo split in two parts that complement each other
eval/                 labelled test cases + evaluation script -> eval/results.json
tests/                offline pytest suite with scripted fake LLMs (no API key needed)
report/               report generator -> report/COE548_Final_Report.pdf
data/lectures/        put the lecture PDFs here (not committed)
```

# Installation

## 1. Python environment

The course recommends Conda with Python 3.11:

```bash
conda create -n llms_project python==3.11.4
```
```bash
conda activate llms_project
```

If you don't use Conda, create a virtual environment instead:

```bash
python3.11 -m venv .venv
```
```bash
source .venv/bin/activate
```

On Windows, use `py -3.11 -m venv .venv` and activate it with `.venv\Scripts\activate`.

## 2. Installing dependencies

As in the course repository, install the project as a Python library:

```bash
pip install -e .
```

This installs everything in `requirements.txt` and makes `import study_assistant` work from anywhere.

# API Key Setup

The project uses Google Gemini through its free tier.

1. Get a key at https://aistudio.google.com/app/apikey. It looks like `AIzaSy...`.
2. Copy `.env.template` to `.env` (`cp .env.template .env`, or `copy .env.template .env` on Windows), then set `GOOGLE_API_KEY` in it:

```
GOOGLE_API_KEY=AIzaSy...
```

`.env` is git-ignored, so the key is never committed. In the same file you can also change file paths (`LECTURES_DIR`, `VECTOR_DB_DIR`, `PROGRESS_FILE`) and the model (`GEMINI_MODEL`, default `gemini-3.5-flash`).

# Data

If you use the submission ZIP, the PDFs and the vector database are already included: skip this section. A clone of the GitHub repository does not include them.

Otherwise, copy the COE548 lecture PDFs into `data/lectures/`, or set `LECTURES_DIR` in `.env` to the folder that holds them. The slides are course material, so they are not committed. Then build the vector database once:

```bash
python -m study_assistant.vector_db_init
```

The free tier allows 100 embedding requests per minute, so the build is throttled to 90 pages per minute and takes about 6 minutes. If it stops, run it again: pages already embedded are skipped. Add `--rebuild` to recreate the database from scratch.

# Running

Terminal chat:

```bash
python main.py
```

The terminal shows each message type, each tool call and each state update. You can add `--thread alice` to start a separate conversation.

Streamlit chat:

```bash
streamlit run streamlit_app.py
```

Scripted demo that goes through every path (add `--step` to pause before each turn):

```bash
python demo.py
```

The demo is also split in two complementary parts. Part 1 covers the graph, the Tutor and Reviewer and the three tools; part 2 covers quiz and grading across turns, the safeguards, memory and thread isolation:

```bash
python demo1.py
```
```bash
python demo2.py
```

Offline tests (no API key needed):

```bash
python -m pytest -q
```

Quantitative evaluation (uses the API):

```bash
python -m eval.run_eval
```

Rebuild the PDF report with the latest evaluation results:

```bash
python report/build_report.py
```

Example session in `main.py`:

```
Enter a message: How does BPE choose which pair to merge? Show me on "low lower lowest"
Enter a message: Quiz me on attention, 3 questions
Enter a message: 1-A, 2-C, 3-B
Enter a message: /state      <- checkpointed state: score_history, active_quiz, turn_count...
Enter a message: /history    <- the MemorySaver checkpoints of this thread
```

## How the course resources were used

| Course resource | Used for | What we changed or added |
|---|---|---|
| `utils/llms.py` | `utils/llms.py` | Gemini instead of OpenAI (as in the course README), temperature per agent, embeddings helper |
| `P3_ToolUse.py` | the `@tool` tools; `create_react_agent` with history slicing in `run_react_agent` | 4 tools; recursion limit; system prompts |
| `P4_VectorDBInit.py` | `vector_db_init.py` | Gemini embeddings, lecture/page metadata for citations, batching with retries, paths from `.env` |
| `P5_LLM_VectorSearch.py` | `search_vector_db` | returns `[lecture, page]` tags and similarity scores; connection is cached |
| `P7_PrintToolOutputs.py` | `utils/printing.py`, `streamlit_app.py` | prints all four message types, every tool call and the `tool_call_id`; the sidebar shows the graph state |
| LangGraph notebooks 1-4 | `state.py`, `nodes.py`, `graph.py`, `main.py` | 9 nodes, 3 conditional edges, a revision cycle, partial updates, `add_messages`, checkpoint inspection |
| SOM notebooks 1-2 | `schemas.py` | 5 schemas with validators; retry and fallback when output is invalid |

Other attribution:

* The BPE algorithm follows the COE548 in-class BPE notebook (lecture L4).
* The prompts follow lecture L18 (Prompting), the temperatures follow the Sampling lecture, and the safeguards follow lecture L19 (AI ethics).
* Libraries: LangChain, LangGraph, langchain-google-genai, Chroma, pypdf, Pydantic, Streamlit, ReportLab.

## Costs

* **Gemini API:** this is the only external service. The chat model is `gemini-3.5-flash` and the embedding model is `gemini-embedding-001`. A new free-tier key allows only about 20 chat requests per day per model, which is enough to try the assistant but not to run the full evaluation (that needs the paid tier).
* **Paid tier:** see current Gemini API pricing. One tutoring turn makes 4 to 6 calls, about 10k tokens.
* **Rate limits:** if you hit free-tier limits, run the evaluation with `EVAL_DELAY=6 python -m eval.run_eval`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named ...` or `command not found: python` | The virtual environment is not active. Run `source .venv/bin/activate` (Mac) or `.venv\Scripts\activate` (Windows) in the project folder, then `pip install -e .` if needed. |
| Windows: "running scripts is disabled on this system" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then activate again. |
| `python3.11` not found | Install Python 3.11 from python.org. On Windows use `py -3.11` instead of `python3.11`. |
| `429 RESOURCE_EXHAUSTED` | Rate limit. A new free-tier key allows about 20 chat requests per day per model. Wait, or use a key with billing enabled. |
| `404 NOT_FOUND` for the model | Google closed the model to new keys. Set another one in `.env`, e.g. `GEMINI_MODEL=gemini-3.5-flash-lite`. |
| `API key not valid` | Check the `GOOGLE_API_KEY=` line in `.env` (no quotes or spaces). |
| `vector_db_init` starts embedding although `vector_db/` exists | Make sure `vector_db/` is directly inside the project folder (next to `README.md`). |
