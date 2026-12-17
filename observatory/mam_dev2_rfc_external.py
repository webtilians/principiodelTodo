"""External RFC Editor metadata only; no network calls and no product writes."""
from calendar import month_name
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid5
import xml.etree.ElementTree as ET

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_dev2_matrix import AuditStore
from observatory.mam_sqlite_dev1 import Grant, retrieve

NS = {"r": "https://www.rfc-editor.org/rfc-index"}


def evaluate(source):
    raw = Path(source).read_bytes()
    index = ET.fromstring(raw)
    months = {name: n for n, name in enumerate(month_name) if name}
    dates, children, cohorts = {}, defaultdict(set), defaultdict(list)
    for entry in index.findall("r:rfc-entry", NS):
        rid = entry.findtext("r:doc-id", namespaces=NS)
        y = entry.findtext("r:date/r:year", namespaces=NS)
        m = entry.findtext("r:date/r:month", namespaces=NS)
        if not (rid and y and m in months):
            continue
        dates[rid] = datetime(int(y), months[m], 1, tzinfo=timezone.utc)
        cohorts[dates[rid]].append(rid)
        for node in entry.findall("r:obsoletes/r:doc-id", NS):
            if node.text:
                children[node.text].add(rid)
    assert len(dates) > 1000, "missing or unexpected RFC index"
    pools = defaultdict(list)
    for rid, descendants in children.items():
        anchor = dates.get(rid)
        if anchor and 2000 <= anchor.year <= 2025 and all(
            d in dates and anchor < dates[d] and dates[d].year <= 2025 for d in descendants
        ):
            pools["single" if len(descendants) == 1 else "multi"].append(rid)
    outcomes = []
    for stratum, pool in sorted(pools.items()):
        selected = sorted(pool, key=lambda x: sha256(("MAM-RFC-2026:" + x).encode()).hexdigest())[:16]
        for rid in selected:
            descendants = sorted(children[rid])
            old_month = dates[rid]
            first, last = min(dates[d] for d in descendants), max(dates[d] for d in descendants)
            end = (last.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(seconds=1)
            key = str(uuid5(NAMESPACE_URL, f"https://www.rfc-editor.org/info/{rid.lower()}"))
            scope = ("rfc-editor-index", rid, "direct-successor")
            grants = {key: Grant(scope, True, True)}
            keys = {key: rid}
            def clock(t):
                return t.isoformat(timespec="minutes")
            def row(ident, text, time, importance):
                return db.add(MemoryRecord(id=ident, content=text, kind=MemoryKind.EPISODIC,
                                           created_at=time.replace(tzinfo=None), importance=importance), alone=True)
            query = f"Vigente desde {clock(old_month)}: {rid}"
            db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
            try:
                row(key, query, old_month, .8)
                for d in descendants:
                    ident = str(uuid5(NAMESPACE_URL, f"rfc-index:{rid}:{d}"))
                    keys[ident] = d
                    grants[ident] = Grant(scope, True, True)
                    row(ident, f"Sustituye {key} desde {clock(dates[d])}: {d}", dates[d], .5)
                for other in sorted(set(cohorts[old_month]) - {rid, *descendants})[:2]:
                    ident = str(uuid5(NAMESPACE_URL, f"rfc-index:outside:{other}"))
                    keys[ident] = other
                    grants[ident] = Grant(("rfc-editor-index", other, "direct-successor"), True, True)
                    row(ident, f"Vigente desde {clock(old_month)}: {other}", old_month, .7)
                for phase, cutoff in (("before", first - timedelta(seconds=1)), ("after", end)):
                    expected = rid if phase == "before" else (descendants[0] if stratum == "single" else None)
                    for name, mode in (("prior", False), ("audit", True)):
                        observed = AuditStore(db, "linked_id")
                        result = retrieve(observed, query, scope, grants, as_of=cutoff, known_at=cutoff,
                                          directed=True, guarded_successors=True, candidate_limit=3,
                                          check_siblings_when_full=mode)
                        ids = result.selected_ids + result.resolution.evidence_ids
                        outcomes.append(dict(rfc=rid, stratum=stratum, phase=phase, mode=name,
                                             successors=descendants, expected=expected,
                                             value=result.resolution.value, status=result.resolution.status,
                                             calls=len(observed.calls),
                                             unsafe=any(grants[k].scope != scope or dates[keys[k]] > cutoff for k in ids)))
            finally:
                db.close()
    return {"source_sha256": sha256(raw).hexdigest(), "eligible": {k: len(v) for k, v in pools.items()},
            "rows": outcomes}


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1]), indent=2, sort_keys=True))
