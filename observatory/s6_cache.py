"""S6. W is S5's `hybrid`, unchanged, called with two lookups in place of the
model calls. Each visible raw record's embedding and per-entry GPT-2 counts are
computed once, when the record is written, into the job's SQLite checkpoint.

At query time W embeds only the query and counts only strings that are not an
entry body: the prefix, the packet head, the final recount and the input. A text
missing from the cache is an error, never a silent fallback.
"""
import sqlite3
import time

from observatory.adaptive_context_s1 import _json
from observatory.s5_arms import END, MID, hybrid, raw_records

TABLE = ("CREATE TABLE packer_cache (id TEXT PRIMARY KEY, account TEXT NOT NULL, "
         "text TEXT NOT NULL, body TEXT NOT NULL, vector BLOB NOT NULL, "
         "size_mid INTEGER NOT NULL, size_end INTEGER NOT NULL)")


def entry_body(record):
    """The packet's per-entry segment, exactly as `s5_arms.fast_pack` builds it."""
    return _json({"id": record.id, "text": record.text})[2:-2]


def write_cache(path, rows, account, cutoff, *, count, encode):
    """Write time. For each visible raw record, one at a time in chronological order:
    embed it alone, count its body with both closing runs, insert one row without a
    commit. Returns the per-record milliseconds of those three steps, the commit's
    milliseconds and the bytes stored per record."""
    import numpy as np

    costs, stored = [], []
    db = sqlite3.connect(path)
    try:
        db.execute(TABLE)
        for r in raw_records(tuple(rows), account, cutoff):
            start = time.perf_counter()
            vector = encode([r.text])
            if (not isinstance(vector, np.ndarray) or vector.dtype != np.float32
                    or vector.ndim != 2 or len(vector) != 1 or not np.isfinite(vector).all()):
                raise ValueError("invalid embedding")
            body = entry_body(r)
            blob = vector[0].tobytes()
            db.execute("INSERT INTO packer_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (r.id, account, r.text, body, blob, count(body + MID),
                        count(body + END)))
            costs.append((time.perf_counter() - start) * 1000)
            stored.append(len(blob) + 16)
        start = time.perf_counter()
        db.commit()
        commit_ms = (time.perf_counter() - start) * 1000
    finally:
        db.close()
    return costs, commit_ms, stored


def read_cache(path, account):
    """Query time: the account's cached vectors by text and counts by segment."""
    import numpy as np

    db = sqlite3.connect(path)
    try:
        found = db.execute("SELECT text, body, vector, size_mid, size_end FROM packer_cache "
                           "WHERE account = ?", (account,)).fetchall()
    finally:
        db.close()
    vectors, sizes = {}, {}
    for text, body, blob, mid, end in found:
        vectors[text] = np.frombuffer(blob, dtype=np.float32)
        sizes[body + MID] = mid
        sizes[body + END] = end
    return vectors, sizes


def lookups(vectors, sizes, count, encode):
    """`count` and `encode` for `hybrid`: cached values, else the model at query time.
    The encode lookup returns the float32 array the batch call would, rows in order."""
    import numpy as np

    def cached_encode(texts):
        query, *rest = texts
        first = encode([query])
        try:
            rows = [vectors[t] for t in rest]
        except KeyError:
            raise ValueError("cache miss") from None
        return np.vstack([first, *rows]) if rows else first

    def cached_count(text):
        found = sizes.get(text)
        return count(text) if found is None else found

    return cached_count, cached_encode


def cached_hybrid(rows, *, account, cutoff, query, count, encode, database):
    """W. Returns (packet, links, split): reading the cache, the model calls made at
    query time, and the rest, in milliseconds."""
    spent = [0.0]

    def timed(model):
        def call(arg):
            start = time.perf_counter()
            try:
                return model(arg)
            finally:
                spent[0] += time.perf_counter() - start
        return call

    begin = time.perf_counter()
    vectors, sizes = read_cache(database, account)
    read = time.perf_counter() - begin
    cached_count, cached_encode = lookups(vectors, sizes, timed(count), timed(encode))
    packet, links = hybrid(rows, account=account, cutoff=cutoff, query=query,
                           count=cached_count, encode=cached_encode, database=database)
    total = time.perf_counter() - begin
    return packet, links, dict(read_ms=read * 1000, model_ms=spent[0] * 1000,
                               rest_ms=(total - read - spent[0]) * 1000)
