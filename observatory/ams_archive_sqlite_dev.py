"""Charge actual SQLite bytes for a disposable archive shadow, including its indices."""
from collections import Counter
from datetime import datetime
import json
import zlib

from observatory import ams_delayed_write_budget_dev as origin
from observatory import ams_pg_revision_transfer_dev as pg
from observatory import ams_python_write_transfer_dev as py
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore, HashEmbeddingProvider
from src.infinito3.types import MemoryKind, MemoryRecord

BANKS = (
    ("strava-apple", origin.ORIGINALS, origin.QUERIES, origin.GOLD),
    ("python-3.12", py.PACKETS, py.QUESTIONS, py.GOLD),
    ("postgresql", pg.PACKETS, pg.CASES, {p.event: p.event for p in pg.PACKETS}),
)
SEEDS = (13, 22, 38, 41)


def make(rows):
    db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider(128))
    for k, p in rows:
        db.add(MemoryRecord(id=k, content=p.body, kind=MemoryKind.EPISODIC,
                            created_at=datetime(2026, 12, 17), importance=.5,
                            metadata={"source": p.source, "event": p.event}), alone=True)
    return db


def size(conn):
    conn.execute("VACUUM")
    return conn.execute("PRAGMA page_size").fetchone()[0] * conn.execute("PRAGMA page_count").fetchone()[0]


def pack(conn, ids):
    conn.execute("CREATE TABLE shadow_body (n INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
    with conn:
        for i in range(0, len(ids), 4):
            chunk = ids[i:i+4]
            bodies = [conn.execute("SELECT content FROM memories WHERE id=?", (k,)).fetchone()[0] for k in chunk]
            blob = zlib.compress(json.dumps(bodies, ensure_ascii=False, separators=(",", ":")).encode())
            block = i // 4
            conn.execute("INSERT INTO shadow_body VALUES (?, ?)", (block, blob))
            conn.executemany("UPDATE memories SET content=? WHERE id=?",
                             [(f"{block}:{offset}", k) for offset, k in enumerate(chunk)])


def hydrate(conn):
    blocks = {n: json.loads(zlib.decompress(raw)) for n, raw in conn.execute("SELECT n,payload FROM shadow_body")}
    with conn:
        for k, ptr in conn.execute("SELECT id,content FROM memories").fetchall():
            n, offset = map(int, ptr.split(":"))
            conn.execute("UPDATE memories SET content=? WHERE id=?", (blocks[n][offset], k))
        conn.execute("DROP TABLE shadow_body")


def truth(db):
    return [tuple(r) for r in db._conn.execute("SELECT * FROM memories ORDER BY id")]


def rankings(db, qs):
    return tuple(tuple(r.id for r in db.search(q, top_k=4, record_access=False)) for _, q, _ in qs)


def compare(batch, qs):
    db = make(batch)
    try:
        conn = db._conn
        before = truth(db)
        raw = size(conn)
        ids = [k for k, _ in batch]
        pack(conn, ids)
        packed = size(conn)
        hydrate(conn)
        assert before == truth(db)
        control = make(batch)
        try:
            assert rankings(db, qs) == rankings(control, qs)
        finally:
            control.close()
    finally:
        db.close()
    return raw, packed


def recent(batch, budget, qs, gold):
    for start in range(len(batch)+1):
        kept = batch[start:]
        db = make(kept)
        try:
            used = size(db._conn)
            if used > budget:
                continue
            labels = {k: gold[p.event] for k, p in kept}
            return len(kept), sum(len({labels[k] for k in hit} & need)
                                  for hit, (_, _, need) in zip(rankings(db, qs), qs, strict=True))
        finally:
            db.close()
    return 0, 0


def evaluate():
    out = {}
    for name, rows, qs, gold in BANKS:
        for copies in (1, 16):
            c = out[f"{name}:{copies}"] = Counter()
            for seed in SEEDS:
                batch = [(f"{i}:{p.rid}", p) for i in range(copies)
                         for p in origin.stream(seed+i, False, rows)]
                raw, packed = compare(batch, qs)
                c.update(orders=1, raw=raw, packed=packed, fits60=packed*100<=raw*60,
                         fits80=packed*100<=raw*80)
                if copies == 1:
                    labels = {k: gold[p.event] for k,p in batch}
                    db = make(batch)
                    try:
                        hits = rankings(db, qs)
                    finally:
                        db.close()
                    c.update(total=sum(len(need) for _,_,need in qs),
                             all_retrieved=sum(len({labels[k] for k in h}&need)
                                               for h, (_,_,need) in zip(hits, qs, strict=True)))
                    for cap in (60, 80):
                        count, hits = recent(batch, raw*cap//100, qs, gold)
                        c.update({f"recent{cap}_records":count, f"recent{cap}_recovered":hits})
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
