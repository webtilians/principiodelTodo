"""Cheaper offline ranking controls, not a semantic embedding comparison.

Freeze the original PostgreSQL questions and paraphrases, budgets, ranking
width and downstream lexical coverage packer. Change only the hash features.
Compare same dimensions to distinguish character features from wider vectors.
No model download, gold-aware rewrite, corpus tuning or external API.
"""
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import re
import unicodedata

from observatory.ams_pg_paraphrase_ceiling_dev import PARAPHRASES, ceiling
from observatory.ams_pg_revision_transfer_dev import CASES, PACKETS
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_flat_five_dev import flat_coverage
from observatory.ams_revision_read_pair_dev import BUDGETS
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord


class CharacterHash(HashEmbeddingProvider):
    """Accent-insensitive word-internal trigrams, same signed hash as words."""
    def embed(self, text):
        text = "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                       if not unicodedata.combining(c))
        freq = Counter()
        for word in re.findall(r"\w+", text):
            padded = f"^{word}$"
            freq.update(padded[i:i + 3] for i in range(len(padded) - 2))
        v = [0.0] * self.dimensions
        for term, n in freq.items():
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            code = int.from_bytes(digest, "big")
            v[code % self.dimensions] += n * (1 if code >> 8 & 1 else -1)
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


def evaluate(corpus=PACKETS, cases=CASES, paraphrases=PARAPHRASES):
    out = {}
    payload = {r.rid: r for r in corpus}
    for seed in SEEDS:
        for alg, cls in (("word", HashEmbeddingProvider), ("char", CharacterHash)):
            for dimensions in (128, 1024):
                db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=cls(dimensions))
                try:
                    for r in stream(seed, originals=corpus):
                        db.add(MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                            created_at=datetime(2026, 12, 16), content=r.body,
                                            metadata={"source": r.source}), alone=True)
                    for (kind, original, expected), paraphrase in zip(cases, paraphrases, strict=True):
                        for form, q in (("original", original), ("paraphrase", paraphrase)):
                            ranked = [payload[r.id] for r in db.search(q, top_k=5, record_access=False)]
                            for cap in BUDGETS:
                                ids, used, _ = flat_coverage(q, ranked, cap)
                                found = len(set(ids) & expected)
                                possible = ceiling(ranked, expected, cap)
                                assert len(ranked) == 5 and used <= cap and found <= possible
                                out.setdefault((form, cap, alg, dimensions, kind), Counter()).update(
                                    candidate=possible, evidence=found, complete=found == len(expected))
                finally:
                    db.close()
    return out


if __name__ == "__main__":
    totals = {}
    for (form, cap, alg, size, _), v in evaluate().items():
        totals.setdefault(f"{form}-{cap}-{alg}{size}", Counter()).update(v)
    print(json.dumps(totals, sort_keys=True))
