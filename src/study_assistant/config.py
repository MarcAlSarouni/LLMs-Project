# Project paths and settings. Every value can be overridden in the .env file,
# so the instructor can change file paths without editing code.

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Folder with the lecture PDFs that are embedded into the vector database
LECTURES_DIR = Path(os.getenv("LECTURES_DIR", PROJECT_ROOT / "data" / "lectures"))
# Persistent Chroma directory (the course scripts use "./vector_db")
VECTOR_DB_DIR = Path(os.getenv("VECTOR_DB_DIR", PROJECT_ROOT / "vector_db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "coe548_lectures")
# JSON log of graded quizzes (read by the get_study_progress tool)
PROGRESS_FILE = Path(os.getenv("PROGRESS_FILE", PROJECT_ROOT / "data" / "progress.json"))

# Retrieval / conversation settings
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))            # passages returned by search_vector_db
HISTORY_WINDOW = int(os.getenv("HISTORY_WINDOW", "8"))  # past messages given to each agent
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))    # tutor <-> reviewer loop bound
AGENT_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "16"))  # bounds ReAct tool loops

# Sampling temperature per agent (COE548 "Sampling" lecture): 0 = near-greedy and reproducible
# for routing, reviewing and grading; higher = more diverse for quiz generation.
TEMPERATURE = {
    "router": 0.0,
    "tutor": 0.2,
    "reviewer": 0.0,
    "quiz_master": 0.7,
    "grader": 0.0,
    "responder": 0.3,
}
