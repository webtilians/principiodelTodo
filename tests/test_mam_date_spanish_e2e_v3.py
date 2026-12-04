"""Spanish DEV with real SQLite ranking; no product behavior."""
import json
import re
from datetime import datetime

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from tests.mam_date_spanish_e2e_fixture import CASES, ROWS
from tests.test_mam_date_validity_v3 import Evidence, SCOPE, control, resolve

TOKEN_LIMIT = 45
DATA = {row[0]: row for row in ROWS}
QUERY = "fecha vigente demo proyecto cobalto"
QUERY_SCOPE = ("cobalto", "demo")
HEAD = re.compile(r"^proyecto ([\wáéíóú]+), (demo|visita)\.\s*acta (\d+):\s*")
OCTOBER = r"(\d{1,2}) de octubre\b"
VALUE = re.compile(r"(?:se confirma|se propone) (?:la demo )?(?:para )?el " + OCTOBER)
TIMING = re.compile(r"(?:con efecto el|a partir del) " + OCTOBER)
REVOCATION = re.compile(r"(?:se revoca|queda anulada) el acta (\d+)\b")
REPLACEMENT = re.compile(r"sustituye al acta (\d+)\b")


def oct_day(n):
    return datetime(2026, 10, int(n)).date()


def extract(text, received):
    lower = text.lower()
    header = HEAD.match(lower)
    if not header:
        return None
    project, event, revision = header.groups()
    # Map the question scope onto the legacy diagnostic reader's scope.
    scope = SCOPE if (project, event) == QUERY_SCOPE else ("other", "other")
    body = lower[header.end():]
    timing = TIMING.search(body)
    effect = oct_day(timing.group(1)) if timing else received
    revocation = REVOCATION.search(body)
    if revocation:
        return Evidence(revision, text, "revoke", received, effect, target=revocation.group(1),
                        scope=scope)
    value = VALUE.search(body)
    if not value:
        return None
    action = "propose" if value.group().startswith("se propone") else "confirm"
    replacement = REPLACEMENT.search(body)
    return Evidence(revision, text, action, received, effect, oct_day(value.group(1)),
                    replacement.group(1) if replacement else None, scope)


def annotated(row):
    _, received, action, effect, day, revision, target, relevant, text = row
    return Evidence(revision, text, action, oct_day(received), oct_day(effect),
                    oct_day(day) if day else None, target, SCOPE if relevant else ("other", "other"))


def retrieved(ids, cutoff):
    store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        for key in ids:
            row = DATA[key]
            if row[1] > cutoff:
                continue
            received = datetime(2026, 10, row[1])
            store.add(MemoryRecord(row[-1], MemoryKind.EPISODIC, 0.5, id=key,
                                   created_at=received, updated_at=received), alone=True)
        return tuple(record.id for record in store.search(QUERY, top_k=2, record_access=False))
    finally:
        store.close()


def raw(keys, limit):
    visible = ((DATA[k][-1], oct_day(DATA[k][1])) for k in keys)
    quoted = [(" ".join(text.split()[:limit]) if limit is not None else text, received)
              for text, received in visible]
    return [event for text, received in quoted if (event := extract(text, received)) is not None]


def output(answer):
    status, when = answer
    return status, when.day if when else None


def run():
    rows = []
    for name, ids, cutoff, known, gold, supports in CASES:
        keys = retrieved(ids, known)
        args = (oct_day(cutoff), oct_day(known))
        observed = raw(keys, TOKEN_LIMIT)
        answers = tuple(output(result) for result in (
            control(observed, *args),
            resolve(observed, *args),
            resolve(raw(keys, None), *args),
            resolve([annotated(DATA[k]) for k in keys], *args),
            resolve([annotated(DATA[k]) for k in ids], *args),
        ))
        rows.append({"case": name, "keys": keys, "gold": gold, "answers": answers,
                     "support_missing": sorted(set(supports) - set(keys))})
    return rows


def metrics(rows):
    arms = ("typed", "temporal", "temporal_unclipped", "annotations_retrieved", "annotations_full")
    return {"scores": {arm: sum(row["answers"][k] == row["gold"] for row in rows)
                       for k, arm in enumerate(arms)},
            "gains": sum(row["answers"][0] != row["gold"] and row["answers"][1] == row["gold"] for row in rows),
            "losses": sum(row["answers"][0] == row["gold"] and row["answers"][1] != row["gold"] for row in rows),
            "revoked_as_active": [sum(row["gold"][0] == "revoked" and row["answers"][k][0] == "active"
                                      for row in rows) for k in range(2)]}


def test_mam_e2e_fixture_and_budget():
    rows = run()
    assert len(rows) == len(CASES)
    assert all(len(set(row["keys"])) == 2 for row in rows)
    # Isolate output from incidental non-unique gold dates or inconsistent labels.
    assert all(row["answers"][4] == row["gold"] for row in rows)
    clipped = next(row for row in rows if row["case"] == "clipped_cancellation")
    assert clipped["answers"][1] != clipped["gold"]
    assert "P" in clipped["keys"]
    assert not REVOCATION.search(" ".join(DATA["P"][-1].lower().split()[:TOKEN_LIMIT]))
    assert REVOCATION.search(DATA["P"][-1].lower())
    assert clipped["answers"][3] == clipped["gold"]


if __name__ == "__main__":
    test_mam_e2e_fixture_and_budget()
    cases = run()
    print(json.dumps({"metrics": metrics(cases), "rows": cases}, ensure_ascii=False))
