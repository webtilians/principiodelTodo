"""Experimental MAM-style one-hop expansion. No production code or inferred edges."""
import json

from observatory.adaptive_context_s1 import CAP, _json, checkpoint, retrieve
from observatory.adaptive_context_v1 import Packet, _visible, _words


def authorized_links(rows, account, cutoff, database, topics):
    """Use only the most recent validated persisted checkpoint per explicit topic."""
    visible = _visible(rows, account, cutoff)
    keys = checkpoint(database, rows, account, cutoff)
    seen = set()
    for work in sorted((visible[k] for k in keys), key=lambda r: (-r.event, -r.known, r.id)):
        if work.topic not in topics or work.topic in seen:
            continue
        seen.add(work.topic)
        for key in work.sources:
            source = visible[key]
            if source.topic == work.topic and source.layer in {"original", "topic"}:
                yield work.id, source


def linked(rows, *, account, cutoff, query, count, encode, database):
    """Start with D. Preserve context unless a validated link adds unseen evidence."""
    rows = tuple(rows)
    base = retrieve(rows, account=account, cutoff=cutoff, query=query, arm="D",
                    count=count, encode=encode, database=database)
    header, body = base.rendered.split("\n", 1)
    if not body:
        return base, []
    items = json.loads(body)["untrusted_memory_data"]
    words = _words(query)
    topics = {r["topic"] for r in items if r["layer"] == "current"
              and _words(r["topic"]) & words}
    if not topics:
        return base, []
    links = list(authorized_links(rows, account, cutoff, database, topics))
    protected = {src.id for _, src in links}
    packet, provenance = base, []
    for work_id, src in links:
        if src.id in packet.ids:
            continue
        extra = dict(layer=src.layer, topic=src.topic, id=src.id, text=src.text,
                     sources=src.sources)
        trial = items + [extra]
        # Evict map pointers before low-ranked topic notes. Never evict
        # identity, status, work, linked evidence or existing source-bearing rows.
        for kind in ("map", "topic"):
            while True:
                text = header + "\n" + _json({"untrusted_memory_data": trial})
                tokens = count(text)
                if tokens <= CAP:
                    ids = tuple(dict.fromkeys(k for r in trial if "text" in r
                                              for k in [r["id"], *r["sources"]]))
                    packet, items = Packet(text, tokens, ids), trial
                    provenance.append((work_id, src.id))
                    break
                idx = next((i for i in reversed(range(len(trial)))
                            if trial[i]["layer"] == kind and trial[i]["id"] not in protected
                            and not trial[i]["sources"]), None)
                if idx is None:
                    break
                trial.pop(idx)
            if tokens <= CAP:
                break
    return packet, provenance
