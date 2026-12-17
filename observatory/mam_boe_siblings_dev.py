"""DEV2 exact BOE docket links are not field-level supersessions."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord

BANK = Path(__file__).with_name("mam_boe_siblings_bank_dev.json")
PREFIX = "BOE-A-"
ARMS = ("latest", "hybrid", "typed")


def roots(m):
    result = {}
    for k, row in m.items():
        assert row["identifier"] == PREFIX + k
        if not row["forward"]:
            result[k] = k
            continue
        assert len(row["forward"]) == 1
        rid, code, word = row["forward"][0]
        assert (code, word) in {("203", "CORRIGE errores"), ("420", "APRUEBA")}
        assert rid.startswith(PREFIX)
        p = rid[len(PREFIX):]
        assert p in m and not m[p]["forward"] and m[p]["published"] < row["published"]
        result[k] = p
    return result


def evaluate():
    b = json.loads(BANK.read_text())
    m = b["metadata"]
    root = roots(m)
    stats, trace = {a: Counter() for a in ARMS}, []
    def day(row):
        return m[row[0]]["published"], row[0]

    for target, field, scope, cutoff, q, expected in b["cases"]:
        entry = {"q": q, "cutoff": cutoff, "expected": expected, "answers": []}
        for seq in (b["rows"], list(reversed(b["rows"]))):
            eligible = [r for r in seq if root[r[0]] == target and day(r)[0] <= cutoff]
            typed = [r for r in eligible if r[1:3] == [field, scope]]
            db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider(128))
            try:
                for rid, _, _, body in eligible:
                    db.add(MemoryRecord(id=rid, content=body, kind=MemoryKind.EPISODIC,
                                        created_at=datetime(2026, 12, 17), importance=.5), alone=True)
                hits = db.search(q, top_k=1, record_access=False) if eligible else []
            finally:
                db.close()
            ranked = {r[0]:r for r in eligible}
            arms = {"latest": max(eligible, key=day, default=None),
                    "typed": max(typed, key=day, default=None),
                    "hybrid": ranked[hits[0].id] if hits else None}
            packet = {}
            for name, row in arms.items():
                answer = row[0] if row else None
                budget = len((PREFIX + answer + "\n" + row[3]).encode()) if row else 0
                assert budget <= 240
                stats[name].update(n=1, exact=answer == expected,
                                   false_when_absent=bool(answer and expected is None),
                                   wrong_field_or_scope=bool(row and row not in typed))
                packet[name] = answer
            entry["answers"].append(packet)
        trace.append(entry)
    return {"stats": stats, "trace": trace}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
