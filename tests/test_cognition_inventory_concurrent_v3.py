"""Cross-request SQLite inventory diagnostic, not a production schema."""
from contextlib import contextmanager, closing
from dataclasses import dataclass
from hashlib import sha256
import json
import sqlite3

SCHEMA = """
CREATE TABLE memory (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
  app_time INTEGER NOT NULL, payload TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE review (low INTEGER NOT NULL);
INSERT INTO review VALUES (0);
"""


@contextmanager
def tx(db, writable=False):
    with closing(sqlite3.connect(db)) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
            yield conn


def seed(db):
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(SCHEMA)
    with tx(db, True) as conn:
        insert(conn, "b", 10)
        insert(conn, "z", 20)


def insert(conn, key, time):
    return conn.execute("INSERT INTO memory (id, app_time, payload) VALUES (?, ?, ?)",
                        (key, time, "payload " + key)).lastrowid


def legacy_page(db, cursor):
    with tx(db) as conn:
        return conn.execute("SELECT app_time,id FROM memory WHERE active=1 "
                            "AND (app_time,id) > (?,?) ORDER BY app_time,id LIMIT 1", cursor).fetchone()


def window(conn, low, high):
    return conn.execute("SELECT seq,id,payload FROM memory WHERE active=1 "
                        "AND seq>? AND seq<=? ORDER BY seq", (low, high)).fetchall()


def fingerprint(rows):
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Snapshot:
    low: int
    high: int
    digest: str


def start(db):
    with tx(db) as conn:
        low = conn.execute("SELECT low FROM review").fetchone()[0]
        # AUTOINCREMENT stores a high-water mark even after all rows are deleted.
        high = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='memory'").fetchone()
        high = high[0] if high else low
        return Snapshot(low, high, fingerprint(window(conn, low, high)))


def page(db, token, after, size=1):
    with tx(db) as conn:
        rows = window(conn, token.low, token.high)
        if fingerprint(rows) != token.digest:
            return "snapshot_changed", ()
        return "ok", tuple(row for row in rows if row[0] > after)[:size]


def advance(db, token, after, review_done):
    with tx(db, True) as conn:
        rows = window(conn, token.low, token.high)
        low = conn.execute("SELECT low FROM review").fetchone()[0]
        if (not review_done or low != token.low or fingerprint(rows) != token.digest
                or any(row[0] > after for row in rows)):
            return False
        conn.execute("UPDATE review SET low=?", (token.high,))
        return True


def test_late_write_goes_in_next_window_without_restart(tmp_path):
    db = tmp_path / "late.db"
    seed(db)
    token = start(db)
    first = page(db, token, 0)
    assert legacy_page(db, (0, "")) == (10, "b")
    with tx(db, True) as conn:
        late = insert(conn, "a", 10)
    assert legacy_page(db, (10, "b")) == (20, "z")
    assert legacy_page(db, (20, "z")) is None  # The guardless cutoff misses "a" forever.
    second = page(db, token, first[1][0][0])
    assert [first[1][0][1], second[1][0][1]] == ["b", "z"]
    assert late > token.high
    assert not advance(db, token, first[1][0][0], True)
    assert not advance(db, token, second[1][0][0], False)
    assert advance(db, token, second[1][0][0], True)
    following = start(db)
    assert page(db, following, following.low) == ("ok", ((late, "a", "payload a"),))


def test_forget_and_replacement_invalidate_without_returning_payload(tmp_path):
    for operation in ("forget", "supersede"):
        db = tmp_path / f"{operation}.db"
        seed(db)
        token = start(db)
        _, first = page(db, token, 0)
        with tx(db, True) as conn:
            if operation == "forget":
                conn.execute("DELETE FROM memory WHERE id='z'")
            else:
                conn.execute("UPDATE memory SET active=0 WHERE id='z'")
                insert(conn, "replacement", 10)
        assert page(db, token, first[0][0]) == ("snapshot_changed", ())
        assert not advance(db, token, token.high, True)
        resumed = start(db)
        status, rows = page(db, resumed, resumed.low, 20)
        assert status == "ok" and resumed.low == 0
        assert [row[1] for row in rows] == (["b"] if operation == "forget" else ["b", "replacement"])


def test_allocator_does_not_reuse_deleted_latest_sequence(tmp_path):
    db = tmp_path / "sequence.db"
    seed(db)
    old = start(db)
    assert advance(db, old, page(db, old, 0, 20)[1][-1][0], True)
    with tx(db, True) as conn:
        conn.execute("DELETE FROM memory WHERE id='z'")
    # All requests, including this differently opened connection, read persisted state.
    with tx(db, True) as conn:
        new_seq = insert(conn, "new", 9)
    assert new_seq > old.high
    after = start(db)
    assert page(db, after, after.low) == ("ok", ((new_seq, "new", "payload new"),))
