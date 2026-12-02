"""IAM-01 hybrid baseline. No generator, seed access, network or model download.

Lexical statistics and vectors are computed only over the authorized snapshot.
No corpus cache survives a query. This deliberately measures the cost of doing
that work; a future index must prove equivalent permission/deletion behavior.
"""
from collections import Counter, OrderedDict
from datetime import date
import hashlib
import math
from pathlib import Path
import re
import time
import unicodedata

from observatory.iam01_contracts import Access, Store, packet, rrf


def terms(text):
    normalized = ''.join(c for c in unicodedata.normalize('NFKD', text.casefold())
                         if not unicodedata.combining(c))
    return re.findall(r'[^\W_]+', normalized, flags=re.UNICODE)


def bm25(query, documents, k1=1.2, b=0.75):
    if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError('invalid BM25 parameters')
    counts = {key: Counter(terms(text)) for key, text in documents.items()}
    lengths = {key: sum(c.values()) for key, c in counts.items()}
    n = len(counts)
    average = sum(lengths.values()) / n if n else 0
    result = dict.fromkeys(documents, 0.0)
    for term in set(terms(query)):
        df = sum(term in c for c in counts.values())
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        for key, c in counts.items():
            frequency = c[term]
            if frequency:
                result[key] += idf * frequency * (k1 + 1) / (
                    frequency + k1 * (1 - b + b * lengths[key] / average))
    return result


def cosine(a, b):
    a, b = tuple(a), tuple(b)
    if not a or len(a) != len(b) or not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError('invalid semantic vector')
    amax, bmax = max(abs(x) for x in a), max(abs(x) for x in b)
    if not amax or not bmax:
        return 0.0
    a, b = tuple(x/amax for x in a), tuple(x/bmax for x in b)
    scale = math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / scale if scale else 0.0


def ordered(scores):
    return sorted(scores, key=lambda key: (-scores[key], key))


class LocalVectors:
    """Existing MeaningRanker, pinned by SHA-256 of all three local files.

    Caller must supply the independently reviewed hashes, not trust a model name.
    Cache is private to this operation and cleared on exit, including exceptions.
    """
    FILES = ('model.safetensors', 'pieces.txt', 'scores.f32')

    def __init__(self, folder, expected):
        folder = Path(folder)
        if set(expected) != set(self.FILES):
            raise ValueError('all model hashes are required')
        for name in self.FILES:
            with (folder / name).open('rb') as handle:
                digest = hashlib.sha256()
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(block)
                actual = digest.hexdigest()
            if actual != expected[name]:
                raise ValueError('model hash mismatch: ' + name)
        from src.infinito3.semantic import MeaningRanker
        self.ranker = MeaningRanker(str(folder), cache_size=0)
        self.hashes = dict(expected)

    def __call__(self, texts):
        cache = OrderedDict()
        try:
            return [tuple(float(x) for x in self.ranker.vector(text, cache)) for text in texts]
        finally:
            cache.clear()


def hybrid(store: Store, query: str, access_now, at: date, vectors,
           *, budget=1024, candidates=100, k=60, rerank=False, labels=False):
    """R or E on one authorized snapshot; vectors accepts only a list of texts.

    Selection settings are the protocol's DEV grid, not selected on test fixtures.
    Returns trace metrics, but makes no efficiency or superiority claim.
    The Store must not be mutated concurrently; access revocation is rechecked.
    """
    if candidates not in (50, 100) or k not in (20, 60):
        raise ValueError('configuration outside preregistered grid')
    start = time.perf_counter()
    access = access_now()
    docs = {}
    for key, r in sorted(store.records.items()):
        if r.kind == 'original' and store.visible(key, access, at):
            prefix = ' '.join(store.labels.of.get(key, ())) + ' ' if labels else ''
            docs[key] = prefix + r.text
    lexical = bm25(query, docs)
    ids = list(docs)
    if ids:
        embedded = vectors([query] + [docs[key] for key in ids])
        if len(embedded) != len(ids) + 1:
            raise ValueError('embedding count mismatch')
        semantic = {key: cosine(embedded[0], embedded[i+1]) for i, key in enumerate(ids)}
    else:
        semantic = {}
    lexical_ids = ordered(lexical)[:candidates]
    semantic_ids = ordered(semantic)[:candidates]
    ranking = rrf([lexical_ids, semantic_ids], set(ids), k)
    if rerank:
        ranking = sorted(ranking, key=lambda key: (-semantic[key], key))
    if access_now() != access:
        raise PermissionError('authorization changed; discard query and retry')
    result = packet(store, ranking, access, at, budget)
    result['trace'] = {
        'arm': 'E' if labels else 'R', 'lexical_ids': lexical_ids,
        'semantic_ids': semantic_ids, 'ranking': ranking,
        'lexical_scored': len(docs), 'semantic_scored': len(docs),
        'embedding_texts': len(docs) + 1 if docs else 0,
        'bytes_read': sum(len(text.encode('utf-8')) for text in docs.values()),
        'elapsed_seconds': time.perf_counter() - start,
        'k': k, 'candidates': candidates, 'rerank': rerank,
    }
    # Do not expose a packet computed under an access context revoked while packing.
    if access_now() != access:
        raise PermissionError('authorization changed; discard packet')
    return result
