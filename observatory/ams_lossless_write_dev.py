"""DEV retention controls with explicit archive framing."""
from collections import Counter
import json
import struct
import zlib

from observatory import ams_delayed_write_budget_dev as origin
from observatory import ams_pg_revision_transfer_dev as pg
from observatory import ams_python_write_transfer_dev as py
from observatory.ams_feedback_write_dev import retrieve


ARMS = ("raw-fit", "frame-one", "frame-four", "archive-ceiling", "save-all")


def raw(rows):
    return b"".join(row.wire + b"\n" for row in rows)


def frame(rows):
    blob = zlib.compress(raw(rows))
    return struct.pack(">I", len(blob)) + blob


def unframe(blob):
    (n,) = struct.unpack_from(">I", blob)
    if n != len(blob) - 4:
        raise ValueError("incorrect frame size")
    return zlib.decompress(blob[4:])


def select(rows, cap, arm):
    if arm == "save-all":
        return rows, len(raw(rows))
    width = {"raw-fit": 1, "frame-one": 1, "frame-four": 4,
             "archive-ceiling": len(rows)}[arm]
    groups = [rows[max(0, end-width):end] for end in range(len(rows), 0, -width)]
    picked, used = [], 0
    for group in groups:
        blob = raw(group) if arm == "raw-fit" else frame(group)
        if used + len(blob) > cap:
            continue
        if arm != "raw-fit" and unframe(blob) != raw(group):
            raise ValueError("archive changed original evidence")
        picked.append(group)
        used += len(blob)
    return tuple(p for group in reversed(picked) for p in group), used


def evaluate():
    out = {}
    for name, rows, qs, gold in (
        ("strava-apple", origin.ORIGINALS, origin.QUERIES, origin.GOLD),
        ("python-3.12", py.PACKETS, py.QUESTIONS, py.GOLD),
        ("postgresql", pg.PACKETS, pg.CASES, {p.event: p.event for p in pg.PACKETS}),
    ):
        for pct in origin.FRACTIONS:
            cap = len(raw(rows)) * pct // 100
            d = out[f"{name}:{pct}"] = {a: Counter() for a in ARMS}
            for seed in origin.SEEDS:
                batch = tuple(origin.stream(seed, False, rows))
                baseline, all_found = [], []
                for a in ("save-all", *ARMS[:-1]):
                    kept, size = select(batch, cap, a)
                    assert a == "save-all" or size <= cap
                    c = d[a]
                    c.update(bytes=size, cap=cap, full_orders=kept == batch)
                    have = {gold[p.event] for p in kept}
                    for i, (_, q, need) in enumerate(qs):
                        found = {gold[p.event] for p in retrieve(kept, q, 4)} & need
                        stored = have & need
                        c.update(total=len(need), stored=len(stored), retrieved=len(found),
                                 complete=found == need)
                        if a == "save-all":
                            all_found.append(found)
                        else:
                            c.update(different_from_all=found != all_found[i])
                        if a == "raw-fit":
                            baseline.append((stored, found))
                        elif a != "save-all":
                            c.update(stored_loss=len(baseline[i][0] - stored),
                                     retrieved_loss=len(baseline[i][1] - found))
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
