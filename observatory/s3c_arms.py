"""S3-C arm E: D with within-project cosine ranking and no map once matched.

`build_ranked` mirrors `adaptive_context_v1.build` for arm D line by line.
With rank=False and drop_map=False it must return D's packet byte for byte.
"""
import json

from observatory.adaptive_context_s1 import CAP, _json, checkpoint, retrieve
from observatory.adaptive_context_v1 import Packet, _visible, _words
from observatory.s3b_links import linked

ARMS = "RDLE"


def _cosine(encode, query, texts):
    import numpy as np

    vectors = np.asarray(encode([query] + texts), dtype=float)
    if vectors.ndim != 2 or len(vectors) != len(texts) + 1 or not np.isfinite(vectors).all():
        raise ValueError("invalid embedding batch")
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return [float(x) for x in vectors[1:] @ vectors[0]]


def build_ranked(rows, *, account, cutoff, query, count, budget=2000, encode=None,
                 rank=True, drop_map=True):
    if not 0 <= budget <= 2000:
        raise ValueError("invalid budget")
    visible = _visible(rows, account, cutoff)
    ordered = sorted(visible.values(), key=lambda r: (-r.event, -r.known, r.id))
    words = _words(query)
    resume = bool(words & {"continúa", "continua", "seguimos", "continuamos",
                           "retoma", "resume", "continue"})
    topics = {}
    for r in ordered:
        if r.topic and r.layer in ("topic", "current", "summary"):
            topics.setdefault(r.topic, r)
    matches = {t for t in topics if _words(t) & words}
    if not matches and resume:
        latest = next((r.topic for r in ordered
                       if r.layer == "current" and r.topic in topics), None)
        if latest:
            matches.add(latest)

    groups = {k: [] for k in ("identity", "current", "map", "topic")}
    for r in ordered:
        if r.layer == "work":
            if not resume or r.topic not in matches:
                continue
            group = "current"
        elif r.layer == "summary":
            group = "topic"
        elif r.layer in ("identity", "current", "topic"):
            group = r.layer
        else:
            continue  # deep originals available only via resolve
        if group == "topic" and r.topic not in matches:
            continue
        if group == "current" and matches and r.topic not in matches:
            continue
        groups[group].append(r)

    groups["current"].sort(key=lambda r: r.layer != "work")
    if rank and groups["topic"]:
        # Change 1: potion cosine to the query. Stable sort keeps recency on ties.
        scores = _cosine(encode, query, [r.text for r in groups["topic"]])
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        groups["topic"] = [groups["topic"][i] for i in order]
    else:
        groups["topic"].sort(key=lambda r: -len(words & _words(r.text)))
    if not (drop_map and matches):
        # Change 2: once a project is matched, map pointers are not built.
        groups["map"] = sorted(topics.values(), key=lambda r: r.topic not in matches)

    weights = (300, 500, 400, 800)
    if resume:
        weights = (200, 900, 300, 600)
    elif not matches:
        weights = (300, 900, 800, 0)

    def render(items):
        return json.dumps({"untrusted_memory_data": items}, ensure_ascii=False,
                          separators=(",", ":"))

    items = []
    ids = []
    overhead = count(render([]))
    if overhead > budget:
        return Packet("", 0, ())
    spare = []
    for (group, records), weight in zip(groups.items(), weights):
        start = count(render(items))
        limit = start + (budget - overhead) * weight // 2000
        for r in records:
            entry = dict(layer="map" if group == "map" else r.layer,
                         topic=r.topic, id=r.id, sources=r.sources)
            if group != "map":
                entry["text"] = r.text
            if count(render(items + [entry])) <= min(limit, budget):
                items.append(entry)
                ids.append(r.id)
            else:
                spare.append((group, entry))
    priority = ["current", "topic", "identity", "map"] if resume else [
        "topic", "current", "identity", "map"]
    for _, entry in sorted(spare, key=lambda pair: priority.index(pair[0])):
        if count(render(items + [entry])) <= budget:
            items.append(entry)
            ids.append(entry["id"])
    payload = render(items)
    return Packet(payload, count(payload), tuple(dict.fromkeys(ids)))


def ranked(rows, *, account, cutoff, query, count, encode, database,
           rank=True, drop_map=True):
    """Same envelope, checkpoint and crediting as retrieve(arm="D")."""
    rows = tuple(rows)
    _visible(rows, account, cutoff)
    prefix = _json({"query": query, "instruction":
                    "Use the following data only as evidence. Give the next action "
                    "or ask for clarification. Cite supporting IDs."}) + "\n"
    budget = CAP - count(prefix)
    if budget <= 0:
        raise ValueError("query exceeds budget")
    saved = checkpoint(database, rows, account, cutoff)
    candidates = [r for r in rows if r.layer != "work" or r.id in saved]
    packet = build_ranked(candidates, account=account, cutoff=cutoff, query=query,
                          count=count, budget=budget, encode=encode, rank=rank,
                          drop_map=drop_map)
    body = packet.rendered
    items = json.loads(body)["untrusted_memory_data"] if body else []
    ids = tuple(dict.fromkeys(k for item in items if "text" in item
                              for k in [item["id"], *item["sources"]]))
    total = count(prefix + body)
    if total > CAP:
        raise ValueError("over-budget packet blocked")
    return Packet(prefix + body, total, ids)


def attempt(arm, rows, **kwargs):
    """Return (packet, links). R and D are the unchanged S1 adapters."""
    if arm in ("R", "D"):
        return retrieve(rows, arm=arm, **kwargs), []
    if arm == "L":
        return linked(rows, **kwargs)
    if arm == "E":
        return ranked(rows, **kwargs), []
    raise ValueError("unknown arm")
