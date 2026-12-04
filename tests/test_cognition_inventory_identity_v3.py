"""Exercise the actual inventory and receipt-time keyset on synthetic SQLite."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import UUID

from cognition.cycle import Engine
from src.infinito3.mcp_server import AgentMemory
from src.infinito3.remote_reflections import _new_since, context
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus

CUT = datetime(2026, 12, 3, 10)
NOW = CUT.replace(tzinfo=timezone.utc) + timedelta(days=1)


def add(agent, number, minutes, day="2026-12-03"):
    at = CUT + timedelta(minutes=minutes)
    return agent.store.add(MemoryRecord(
        content=f"Completely fictional observation {number}", kind=MemoryKind.EPISODIC,
        importance=.5, id=str(UUID(int=number)), created_at=at, updated_at=at,
        metadata={"said_at": day}), alone=True)


def reference_pages(db, limit):
    """Fixed SQLite snapshot, test only. ID gives a stable tie across page boundaries."""
    columns = "SELECT id, created_at FROM memories WHERE status = ? AND created_at > ? "
    args = (MemoryStatus.ACTIVE.value, CUT.isoformat())
    cursor = None
    ids = []
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("BEGIN")
        while True:
            where, after = ("", ()) if cursor is None else (
                "AND (created_at, id) > (?, ?) ", (cursor[1], cursor[0]))
            page = conn.execute(columns + where + "ORDER BY created_at, id LIMIT ?",
                                (*args, *after, limit)).fetchall()
            if not page:
                return ids
            ids.extend(row[0] for row in page)
            cursor = page[-1]


def fixture(db, count):
    agent = AgentMemory(db)
    try:
        # Receipt-before-cutoff and at-cutoff are both excluded by the reference.
        add(agent, 1, -3)
        at_cutoff = add(agent, 2, 0)
        retroactive = add(agent, 3, 1, "2026-11-28")
        for idx in range(count):
            # Descending IDs within tied receipt times exercise ID tie-break, not rowid.
            add(agent, 10_000 - idx, 2 + idx // 4)
        active = agent.store.all()
        data = {"reflections": []}
        methods = {
            "reflection_context": lambda since: context(data, active, since=since),
            "list_memories": agent.list_memories,
            "reflection_list": lambda **_: "",
            "task_list": lambda: "",
        }
        got = Engine.inventory(SimpleNamespace(infinito=SimpleNamespace(
            call=lambda name, **kwargs: methods[name](**kwargs))), CUT.replace(tzinfo=timezone.utc), NOW)
        expected = [r.id for r in sorted(_new_since(active, CUT.replace(tzinfo=timezone.utc)),
                                         key=lambda r: (r.created_at, r.id))]
        assert all(reference_pages(db, limit) == expected for limit in (1, 3, 20, 100))
        return {"reported": got["reported_new"], "shown": got["shown_new"],
                "source_complete": got["source_complete"], "missing": sorted(set(expected) - set(got["ids"])),
                "unexpected": sorted(set(got["ids"]) - set(expected)), "exact": len(expected),
                "retroactive": retroactive.id, "at_cutoff": at_cutoff.id}
    finally:
        agent.close()


def run():
    with TemporaryDirectory() as tmp:
        return fixture(f"{tmp}/short.db", 30), fixture(f"{tmp}/long.db", 205)


def test_current_inventory_count_can_hide_a_different_id():
    small, large = run()
    assert small["reported"] == small["shown"] == small["exact"] == 31
    assert small["source_complete"] and small["missing"] == [small["retroactive"]]
    assert small["unexpected"] == [small["at_cutoff"]]
    assert large["reported"] == large["exact"] == 206
    assert large["shown"] == 200 and not large["source_complete"]
    assert large["retroactive"] in large["missing"] and not large["unexpected"]


if __name__ == "__main__":
    test_current_inventory_count_can_hide_a_different_id()
    print(json.dumps(run(), ensure_ascii=False))
