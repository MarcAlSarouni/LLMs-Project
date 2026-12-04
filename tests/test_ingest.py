"""Builds a real Chroma index from lecture PDFs using deterministic fake embeddings (offline)."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from study_assistant import config, tools, vector_db_init


def test_ingest_and_search_real_chroma(monkeypatch, tmp_path):
    pdfs = sorted(config.LECTURES_DIR.glob("*.pdf"))
    if not pdfs:
        pytest.skip("no lecture PDFs in data/lectures")
    lect = tmp_path / "lectures"
    lect.mkdir()
    for p in pdfs[:2]:
        (lect / p.name).write_bytes(p.read_bytes())
    monkeypatch.setattr(config, "LECTURES_DIR", lect)
    monkeypatch.setattr(config, "VECTOR_DB_DIR", tmp_path / "db")
    emb = DeterministicFakeEmbedding(size=64)

    n = vector_db_init.build_vector_db(rebuild=True, embeddings=emb, pages_per_minute=0)
    assert n > 10  # one document per non-empty slide
    assert vector_db_init.build_vector_db(embeddings=emb, pages_per_minute=0) == n  # complete: nothing re-embedded

    # an interrupted build resumes: missing pages are added, no duplicates
    store = vector_db_init.get_vector_store(emb)
    some_ids = store.get(include=[])["ids"][:5]
    store.delete(ids=some_ids)
    assert store._collection.count() == n - 5
    assert vector_db_init.build_vector_db(embeddings=emb, pages_per_minute=0) == n

    tools.set_vector_store(store)
    try:
        out = tools.search_vector_db.invoke({"query": "anything"})
    finally:
        tools.set_vector_store(None)
    assert out.count("similarity=") == config.RAG_TOP_K
    assert ", p." in out
    assert vector_db_init.lecture_label("COE548_L7.pdf") == "L7"
