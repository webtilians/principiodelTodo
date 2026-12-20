"""Finding memories by meaning: what recall hands the agent when it cannot hand everything."""
import os

import pytest

from src.infinito3.mcp_server import SHOW_ALL_UP_TO, AgentMemory


class LatestFirst:
    """A stand-in for the model: the later a memory, the closer its meaning."""

    def rank(self, query, texts):
        return list(range(len(texts)))[::-1]


@pytest.fixture
def memory(tmp_path):
    agent_memory = AgentMemory(str(tmp_path / "memory.db"), ranker=LatestFirst())
    for n in range(30):
        agent_memory.remember(f"Mi proyecto número {n} usa la librería {n} para procesar datos.")
    yield agent_memory
    agent_memory.close()


def test_a_limit_hands_over_only_the_closest_in_meaning_oldest_first(memory):
    lines = [line for line in memory.recall("lo que sea", limit=5).splitlines() if line.startswith("[")]
    assert [line.split('"')[1].split()[3] for line in lines] == ["25", "26", "27", "28", "29"]


def test_without_a_limit_every_memory_comes_while_there_are_few(memory):
    assert SHOW_ALL_UP_TO >= 30
    assert sum(line.startswith("[") for line in memory.recall("lo que sea").splitlines()) == 30


@pytest.mark.skipif(not os.environ.get("INFINITO_EMBEDDINGS"), reason="needs the model (INFINITO_EMBEDDINGS)")
def test_the_model_finds_answers_that_share_no_word_with_the_question():
    from src.infinito3.semantic import ranker_from

    ranker = ranker_from(os.environ["INFINITO_EMBEDDINGS"])
    memories = [f"Mi proyecto número {n} usa la librería {n} para procesar datos." for n in range(40)] + [
        "Ahora mismo mis canciones favoritas son Iris de Goo Goo Dolls y Duvet de bôa.",
        "Tengo una Renault Trafic de 2003 que uso como furgoneta.",
        "Mi perra se llama Nena.",
    ]
    for question, answer in (("¿Qué música me gusta?", "canciones"), ("¿Qué coche tengo?", "Trafic"),
                             ("¿Tengo mascota?", "Nena"), ("What's my dog called?", "Nena")):
        top = [memories[i] for i in ranker.rank(question, memories)[:5]]
        assert any(answer in text for text in top), question


def test_a_cache_of_its_own_keeps_texts_out_of_the_rankers_shared_one():
    """A team's space ranks with its own cache (remote_teams.py), so its words never sit in the one everyone shares."""
    from collections import OrderedDict

    np = pytest.importorskip("numpy")
    from src.infinito3.semantic import MeaningRanker

    ranker = MeaningRanker("unused")
    ranker._ids = {}  # loaded: no model needed for this
    ranker._vectors = np.eye(3, dtype=np.float32)
    ranker.pieces = lambda text: [len(text) % 3]
    own = OrderedDict()
    assert ranker.rank("abc", ["ab", "abc"], cache=own) == [1, 0]
    assert set(own) == {"ab", "abc"} and len(ranker._cache) == 0
    ranker.rank("abc", ["ab"])
    assert set(ranker._cache) == {"ab", "abc"}


def test_ranking_more_texts_than_the_cache_holds_works_each_vector_out_once_not_on_every_call():
    """The cache is a queue that drops its oldest: walking more texts than it holds, in the same order, lost every
    vector just before it was needed again, and recall with thousands of memories took minutes (20/12/2026)."""
    np = pytest.importorskip("numpy")
    from src.infinito3 import semantic

    ranker = semantic.MeaningRanker("unused", cache_size=10)
    ranker._ids = {}
    ranker._vectors = np.eye(3, dtype=np.float32)
    worked = []
    ranker.pieces = lambda text: worked.append(text) or [len(text) % 3]
    texts = ["x" * n for n in range(1, 41)]
    ranker.rank("query one", texts)
    assert sorted(worked) == sorted(texts + ["query one"])  # each text once, and the query
    worked.clear()
    ranker.rank("query two", texts)
    assert worked == ["query two"]  # the second call worked out only its query: every text was kept


def test_the_cache_stops_growing_at_its_limit(monkeypatch):
    np = pytest.importorskip("numpy")
    from src.infinito3 import semantic

    monkeypatch.setattr(semantic, "MAX_CACHE", 20)
    ranker = semantic.MeaningRanker("unused", cache_size=10)
    ranker._ids = {}
    ranker._vectors = np.eye(3, dtype=np.float32)
    ranker.pieces = lambda text: [len(text) % 3]
    ranker.rank("a", ["x" * n for n in range(1, 101)])
    assert len(ranker._cache) == 20
