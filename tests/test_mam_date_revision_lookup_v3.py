"""One directed lookup of the revision mentioned by the hybrid result."""
from dataclasses import replace
from datetime import datetime
import json

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from tests.mam_date_revision_lookup_fixture import CASES
from tests.test_mam_date_spanish_e2e_v3 import QUERY, TOKEN_LIMIT, extract, oct_day, output
from tests.test_mam_date_validity_v3 import INSUFFICIENT, SCOPE, resolve


def inspect_case(docs, as_of, cutoff):
    store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    data = {}
    try:
        for index, (day, text) in enumerate(docs):
            if day <= cutoff:
                key = str(index)
                data[key] = day, text
                stamp = datetime(2026, 10, day)
                store.add(MemoryRecord(text, MemoryKind.EPISODIC, 0.5, id=key,
                                       created_at=stamp, updated_at=stamp), alone=True)

        def search(query, n):
            return tuple(row.id for row in store.search(query, top_k=n, record_access=False))

        def event(key, clipped=True):
            day, text = data[key]
            if clipped:
                text = " ".join(text.split()[:TOKEN_LIMIT])
            return extract(text, oct_day(day))

        when, observed = oct_day(as_of), oct_day(cutoff)
        baseline = search(QUERY, 2)

        def read(keys, *, clipped=True, blind_scope=False):
            events = [entry for key in keys if (entry := event(key, clipped)) is not None]
            if blind_scope:
                events = [replace(entry, scope=SCOPE) for entry in events]
            return resolve(events, when, observed)

        def directed(blind_scope=False):
            anchors = [(key, entry) for key in baseline
                       if (entry := event(key)) is not None and entry.scope == SCOPE
                       and entry.action == "confirm"]
            if len(anchors) != 1:
                return baseline, read(baseline), "missing_or_multiple_anchors"
            key, anchor = anchors[0]
            options = []
            for candidate in search(f"{QUERY} acta {anchor.key} anula revoca sustituye", 4):
                if candidate == key:
                    continue
                entry = event(candidate)
                if (entry and entry.target == anchor.key and entry.effective <= when
                        and entry.action in {"confirm", "revoke"}
                        and (blind_scope or entry.scope == SCOPE)):
                    options.append(candidate)
            if not options:
                return baseline, read(baseline), "no_visible_link"
            if len(options) > 1:
                return baseline, INSUFFICIENT, "multiple_links_budget"
            keys = (key, options[0])
            return keys, read(keys, blind_scope=blind_scope), "linked"

        keys, answer, reason = directed()
        _, unsafe, _ = directed(blind_scope=True)
        return baseline, keys, reason, tuple(output(answer) for answer in
                    (read(baseline), answer, unsafe, read(data, clipped=False)))
    finally:
        store.close()


def run():
    rows = []
    for name, docs, as_of, cutoff, gold in CASES:
        baseline, chosen, reason, answers = inspect_case(docs, as_of, cutoff)
        rows.append({"name": name, "gold": gold, "baseline": baseline, "chosen": chosen,
                     "reason": reason, "answers": answers})
    return rows


def summary(rows):
    return {"correct": [sum(row["gold"] == row["answers"][k] for row in rows) for k in range(4)],
            "gains": sum(row["gold"] != row["answers"][0] and row["gold"] == row["answers"][1] for row in rows),
            "losses": sum(row["gold"] == row["answers"][0] and row["gold"] != row["answers"][1] for row in rows),
            "revoked_as_active": [sum(row["gold"][0] == "revoked" and row["answers"][k][0] == "active"
                                      for row in rows) for k in range(4)]}


def test_mam_directed_lookup_budget_and_scope():
    rows = {row["name"]: row for row in run()}
    assert len(rows) == len(CASES)
    assert all(len(set(row["baseline"])) == len(set(row["chosen"])) == 2 for row in rows.values())
    for name in ("other_project", "other_event"):
        row = rows[name]
        assert row["reason"] != "linked"
        assert row["chosen"] == row["baseline"]
    assert rows["before_effect"]["reason"] != "linked"


if __name__ == "__main__":
    test_mam_directed_lookup_budget_and_scope()
    rows = run()
    print(json.dumps({"summary": summary(rows), "rows": rows}, ensure_ascii=False))
