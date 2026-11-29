import pytest
from langchain_core.documents import Document

from fakes import FakeProvider
from study_assistant import config, nodes, tools


class FakeStore:
    """Stands in for Chroma: returns fixed lecture slides."""

    def __init__(self):
        self.docs = [
            Document(page_content="BPE merges the most frequent adjacent pair of symbols.",
                     metadata={"lecture": "L4", "page": 12}),
            Document(page_content="Temperature rescales the logits before the softmax.",
                     metadata={"lecture": "Sampling", "page": 3}),
        ]
        self.queries = []

    def similarity_search_with_relevance_scores(self, query, k=4):
        self.queries.append(query)
        return [(doc, 0.9 - 0.1 * i) for i, doc in enumerate(self.docs[:k])]


@pytest.fixture
def provider(monkeypatch, tmp_path):
    fake = FakeProvider()
    monkeypatch.setattr(nodes, "get_llm", fake.get_llm)
    monkeypatch.setattr(nodes, "get_structured_output_llm", fake.get_structured_output_llm)
    monkeypatch.setattr(config, "PROGRESS_FILE", tmp_path / "progress.json")
    store = FakeStore()
    tools.set_vector_store(store)
    fake.store = store
    yield fake
    tools.set_vector_store(None)
