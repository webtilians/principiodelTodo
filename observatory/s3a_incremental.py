"""S3-A. Incremental admission for the locked GPT-2/compact JSON pair only."""
import json

from observatory.adaptive_context_s1 import CAP, _json, checkpoint
from observatory.adaptive_context_v1 import Packet, _visible, _words


def build_fast(rows, *, account, cutoff, query, count, budget):
    # Mirror frozen D's routing and priority without touching the comparator.
    arm = "D"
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
            if arm != "D" or not resume or r.topic not in matches:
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
    groups["topic"].sort(key=lambda r: -len(words & _words(r.text)))
    if arm != "B":
        groups["map"] = sorted(topics.values(), key=lambda r: r.topic not in matches)

    weights = (300, 500, 0, 1200)
    if arm != "B":
        weights = (300, 500, 400, 800)
        if resume:
            weights = (200, 900, 300, 600)
        elif not matches:
            weights = (300, 900, 800, 0)

    empty = _json({"untrusted_memory_data": []})
    total = overhead = count(empty)
    if overhead > budget:
        return Packet("", 0, ())
    # GPT-2 pretokenization separates punctuation from a following letter.
    # Split each entry just before 'layer', carrying its opening {" on the
    # preceding segment. Count both possible endings with punctuation attached.
    before = count(empty[:-2] + '{"')
    accepted = []
    spare = []
    lengths = {}

    def admit(entry, limit):
        nonlocal before, total
        # The four mandatory keys each require a word and punctuation run.
        if limit - before < 8:
            return False
        key = (entry["layer"], entry["id"])
        length = lengths.get(key)
        if length is None:
            segment = _json(entry)[2:]
            length = count(segment + "]}")
            lengths[key] = length
        if before + length > limit:
            return False
        total = before + length
        before += count(_json(entry)[2:] + ',{"')
        accepted.append(entry)
        return True

    for (group, records), weight in zip(groups.items(), weights):
        limit = min(budget, total + (budget - overhead) * weight // 2000)
        for r in records:
            entry = dict(layer="map" if group == "map" else r.layer,
                         topic=r.topic, id=r.id, sources=r.sources)
            if group != "map":
                entry["text"] = r.text
            if not admit(entry, limit):
                spare.append((group, entry))
    priority = ["current", "topic", "identity", "map"] if resume else [
        "topic", "current", "identity", "map"]
    for _, entry in sorted(spare, key=lambda pair: priority.index(pair[0])):
        if budget - before < 8:
            break
        admit(entry, budget)
    payload = _json({"untrusted_memory_data": accepted})
    if count(payload) != total:
        raise ValueError("unexpected GPT-2 segment boundary")
    return Packet(payload, total, tuple(dict.fromkeys(r["id"] for r in accepted)))


def fast(rows, *, account, cutoff, query, count, database):
    prefix = _json({"query": query, "instruction":
                    "Use the following data only as evidence. Give the next action "
                    "or ask for clarification. Cite supporting IDs."}) + "\n"
    budget = CAP - count(prefix)
    if budget <= 0:
        raise ValueError("query exceeds budget")
    rows = tuple(rows)
    saved = checkpoint(database, rows, account, cutoff)
    candidates = [r for r in rows if r.layer != "work" or r.id in saved]
    packet = build_fast(candidates, account=account, cutoff=cutoff, query=query,
                        count=count, budget=budget)
    body = packet.rendered
    items = json.loads(body)["untrusted_memory_data"] if body else []
    ids = tuple(dict.fromkeys(k for item in items if "text" in item
                              for k in [item["id"], *item["sources"]]))
    total = count(prefix + body)
    if total > CAP:
        raise ValueError("over-budget packet blocked")
    return Packet(prefix + body, total, ids)
