"""Exact JSON vector compression in a disposable SQLite footprint experiment."""
from collections import Counter
import json
import zlib

from observatory import ams_archive_sqlite_dev as base
from observatory import ams_delayed_write_budget_dev as origin

ARMS = {"body": (True, False), "vectors": (False, True), "both": (True, True)}


def transcode(conn, encode):
    with conn:
        for rid, v in conn.execute("SELECT id,embedding_json FROM memories").fetchall():
            if v is not None:
                repl = zlib.compress(v.encode()) if encode else zlib.decompress(v).decode()
                conn.execute("UPDATE memories SET embedding_json=? WHERE id=?", (repl, rid))


def compare(batch, qs):
    db = base.make(batch)
    try:
        conn = db._conn
        before = base.truth(db)
        observed = base.rankings(db, qs)
        raw = base.size(conn)
        result = {}
        for arm, (bodies, vectors) in ARMS.items():
            if bodies:
                base.pack(conn, [rid for rid, _ in batch])
            if vectors:
                transcode(conn, True)
            result[arm] = base.size(conn)
            if bodies:
                base.hydrate(conn)
            if vectors:
                transcode(conn, False)
            assert before == base.truth(db)
            db._token_cache.clear()
            db._vector_cache.clear()
            assert observed == base.rankings(db, qs)
        return raw, result
    finally:
        db.close()


def evaluate():
    out = {}
    for name, rows, qs, _ in base.BANKS:
        for copies in (1, 16):
            by = out[f"{name}:{copies}"] = {a: Counter() for a in ARMS}
            for seed in base.SEEDS:
                batch = [(f"{i}:{p.rid}", p) for i in range(copies)
                         for p in origin.stream(seed+i, False, rows)]
                raw, compressed = compare(batch, qs)
                for a, bound in compressed.items():
                    by[a].update(n=1, raw=raw, packed=bound, fits60=100*bound<=60*raw,
                                 fits80=100*bound<=80*raw)
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
