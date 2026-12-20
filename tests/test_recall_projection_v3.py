"""Compare the SQLite recall projection against the full-record path on the same image."""
from datetime import datetime

import pytest

from src.infinito3.mcp_server import AgentMemory, LINKED_HEADER
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore, HashEmbeddingProvider
from src.infinito3.types import MemoryKind, MemoryRecord


class FullStore(SQLiteCognitiveMemoryStore):
    def recall_rows(self):
        raise AssertionError("a custom store must keep its all() path")


class First:
    def rank(self, query, texts):
        return list(range(len(texts)))


@pytest.mark.parametrize("ranker", [None, First()])
def test_recall_projection(ranker):
    provider = HashEmbeddingProvider(256)
    store = SQLiteCognitiveMemoryStore.from_bytes(None, provider)
    for i, project in enumerate(["Acme", "", "Else", "Acme", "Acme", "Acme"]):
        meta = dict(project=project, author="A", source="import", kind="fact" if i != 3 else "pending")
        if i == 1:
            meta.update(said_at="2024-01-01", photo="photo")
        store.add(MemoryRecord(f"Acme café {i}", MemoryKind.EPISODIC, .7, id=str(i),
                               created_at=datetime(2026, 1, 1), metadata=meta), alone=True)
    with store._conn:
        store._conn.execute("UPDATE memories SET status='superseded' WHERE id='4'")
        store._conn.execute("UPDATE memories SET status='forgotten' WHERE id='5'")
    reference = AgentMemory(store=FullStore.from_bytes(store.to_bytes(), provider), ranker=ranker)
    candidate = AgentMemory(store=store, ranker=ranker)
    links = [dict(ids=list("012345"), statement="same trip")]
    try:
        for project in (None, "ACME", "missing"):
            for kind in (None, "fact", "pending"):
                for limit in (None, 1, 2):
                    args = ("café", limit, project, kind, links)
                    assert candidate.recall(*args) == reference.recall(*args)
        answer = candidate.recall("café", 1, "Acme", "fact", links)
        assert LINKED_HEADER in answer and "has a photo" in answer
        assert all(f"[{i}]" not in answer for i in "2345")
        assert "Joined to [" in answer
    finally:
        reference.close()
        candidate.close()
