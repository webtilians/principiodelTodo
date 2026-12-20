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


def _tiny_ranker(extra=()):
    """A ranker with a small hand-made vocabulary, no model on disk."""
    np = pytest.importorskip("numpy")
    from src.infinito3.semantic import MeaningRanker, SPACE

    vocab = ["[PAD]", "[UNK]", SPACE, SPACE + "a", SPACE + "ab", "b", "c", "ab", "bc", SPACE + "c", "a", "d", "ñ",
             SPACE + "ca", "ca", *extra]
    ranker = MeaningRanker("unused")
    ranker._ids = {piece: i for i, piece in enumerate(vocab)}
    ranker._scores = np.array([-5.0 - 0.37 * i % 3 for i in range(len(vocab))], dtype=np.float32)
    ranker._longest = max(len(p) for p in vocab)
    ranker._unknown = 1
    ranker._unknown_score = float(ranker._scores.min()) - 10.0
    ranker._by_word = not any(SPACE in piece[1:] for piece in vocab)
    return ranker


def _whole_text_pieces(ranker, text):
    """pieces() as it was before words were kept: one segmentation of the whole text."""
    import unicodedata

    from src.infinito3.semantic import SPACE

    return ranker._segment(SPACE + SPACE.join(unicodedata.normalize("NFKC", text).split()))


def test_pieces_word_by_word_are_the_same_as_for_the_whole_text():
    import random

    ranker = _tiny_ranker()
    rng = random.Random(7)
    for _ in range(300):
        text = " ".join("".join(rng.choice("abcdñxe\t\n\u200b") for _ in range(rng.randint(1, 8)))
                        for _ in range(rng.randint(0, 12)))
        assert ranker.pieces(text) == _whole_text_pieces(ranker, text), repr(text)


def test_pieces_of_an_empty_text_stay_what_they_were():
    ranker = _tiny_ranker()
    for text in ("", "   ", "\n\t"):
        assert ranker.pieces(text) == _whole_text_pieces(ranker, "") != []


def test_a_word_is_segmented_once_however_many_texts_hold_it():
    ranker = _tiny_ranker()
    calls = []
    real = ranker._segment
    ranker._segment = lambda text: calls.append(text) or real(text)
    ranker.pieces("ab ca ab")
    ranker.pieces("ca ab ab")
    assert sorted(calls) == ["\u2581ab", "\u2581ca"]


def test_the_words_kept_stop_growing_at_their_limit(monkeypatch):
    import src.infinito3.semantic as semantic

    monkeypatch.setattr(semantic, "MAX_WORDS", 3)
    ranker = _tiny_ranker()
    for n in range(10):
        ranker.pieces(f"a{n}")
        assert len(ranker._words) <= 3
    assert ranker.pieces("ab ca") == _whole_text_pieces(ranker, "ab ca")


def test_a_vocabulary_with_a_piece_across_a_space_segments_the_whole_text():
    from src.infinito3.semantic import SPACE

    ranker = _tiny_ranker(extra=("a" + SPACE + "b",))  # such a piece would span two words
    assert ranker._by_word is False
    assert ranker.pieces("a b ab") == _whole_text_pieces(ranker, "a b ab")
    assert ranker._words == {}


@pytest.mark.skipif(not os.environ.get("INFINITO_EMBEDDINGS"), reason="needs the model (INFINITO_EMBEDDINGS)")
def test_with_the_real_model_the_pieces_and_the_ranking_are_unchanged_by_keeping_words():
    from src.infinito3.semantic import ranker_from

    ranker = ranker_from(os.environ["INFINITO_EMBEDDINGS"])
    assert ranker.pieces("x") is not None and ranker._by_word is True
    texts = ["Mi perra se llama Nena.", "Tengo una Renault Trafic de 2003 que uso como furgoneta.", "日本語 テスト",
             "Ahora mismo mis canciones favoritas son Iris de Goo Goo Dolls y Duvet de bôa.", "ñandú\ty  e\u0301", ""]
    for text in texts:
        assert ranker.pieces(text) == _whole_text_pieces(ranker, text), text
