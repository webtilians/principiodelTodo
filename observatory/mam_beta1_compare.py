"""MAM-BETA-1 offline comparison: the current memory and S1.16-D on the same synthetic conversations.

docs/MAM_BETA1_PROTOCOL_2026-12-19.md, section "Offline comparison". Synthetic only; no model is called.

- Current flow: each message of a conversation is written with AgentMemory.remember (project tag = the
  conversation), in order; after each one, recall's packet for the tracked detail is read within 2,000 tokens.
  The ranking is the store's own search (no meaning ranker, as a local memory without model files).
- D: its decisions are read from the #388 live archives (trial16-<panel>/s116.json, arm D, three passes), which
  observatory/mam_beta1_parity.py p2 checks the transcription rebuilds exactly. Labels are read only to score.

Write (W) and retrieval (R) are scored apart. Two answer-level views, both labelled as what they are:
- D: the active proof (or nothing, with or without pending alternatives).
- latest-wins proxy: the venue of the latest message so far that names the detail's subject and exactly one
  venue, as an agent following "the later is usually current" would read the packet. It is a proxy, not a model.

    python -m observatory.mam_beta1_compare --artifacts DIR [--out FILE] [--review-packet FILE --review-key FILE]

--review-packet writes every disagreement between D and the proxy and a 20% sample (at least 10) of agreements,
shuffled with a fixed seed and with the two answers in random order as A and B; --review-key writes which is which.

Diagnostics beyond the protocol, reported as such: base_gold_in_packet (the message that set the current gold is in
recall's packet, which here shows every active memory of the conversation), proxy_named and proxy_named_right (how
often the proxy names a venue at all, and how often that venue is the gold one).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 2000
REVIEW_SEED = 2320


def _setup():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mam_beta1_parity as parity

    return parity


def conversations(s116):
    """(panel, group, dataset) for multi, single and dual, grouped as #388 archived them."""
    from scripts import mam_s113

    yield "multi", None, list(s116.cases())
    rows = list(mam_s113.fixtures())
    for panel in ("single", "dual"):
        sizes = {}
        for p, lang, name, track, tags, d in rows:
            if p == panel:
                sizes.setdefault(str(len(d[0])), []).append(d)
        for size, dataset in sorted(sizes.items()):
            yield panel, size, dataset


def gold_runs(targets):
    """For each turn: (gold event tuple or None, turn of the message that set the current gold)."""
    out, start = [], None
    for j, target in enumerate(targets):
        if target is not None and (j == 0 or targets[j - 1] != target):
            start = j
        out.append((target, start if target is not None else None))
    return out


def baseline(dataset, reader_mod, count_tokens):
    """The current memory on each conversation: per turn, written answer, recall packet and search order."""
    from src.infinito3.mcp_server import AgentMemory

    results = []
    with tempfile.TemporaryDirectory(prefix="mam_beta1_cmp_") as tmp:
        memory = AgentMemory(str(Path(tmp) / "memory.db"))
        try:
            for i, (msgs, events, detail, note, targets) in enumerate(dataset):
                project = f"conversation{i:03d}"
                turn_of, rows = {}, []
                for j, message in enumerate(msgs):
                    said = memory.remember(message, kind="fact", project=project, source="synthetic")
                    stored = re.match(r"Remembered as (\S+?)\.", said)
                    if stored:
                        turn_of.setdefault(stored.group(1), j)
                    packet = memory.recall(detail, project=project)
                    allowed = {r.id for r in memory._active(project)}
                    order = [turn_of.get(r.id) for r in memory.store.search(detail, top_k=200, record_access=False)
                             if r.id in allowed]
                    complete = "Selection is not exhaustive." not in packet  # recall showed every active memory
                    rows.append(dict(stored=bool(stored), disagree="may disagree" in said,
                                     packet_tokens=count_tokens(packet), order=[t for t in order if t is not None],
                                     shown=sorted(t for i_, t in turn_of.items() if i_ in allowed and complete)))
                superseded = sum(1 for r in memory.store.all(include_inactive=True)
                                 if r.metadata.get("project") == project and r.status.value != "active")
                results.append(dict(rows=rows, superseded=superseded))
        finally:
            memory.close()
    return results


def venues_in(text, events):
    return {e[0] for e in events if re.search(r"(?<!\w)" + re.escape(e[0]) + r"(?!\w)", text)}


def proxy_answer(msgs, events, detail, j, reader_mod):
    """Latest-wins: the venue of the latest message up to j naming the detail's subject and exactly one venue."""
    wanted = reader_mod.topics(detail)
    for t in range(j, -1, -1):
        if t == 0:
            return None  # the opening lists every venue; it assigns none
        text = msgs[t]
        named = venues_in(text, events)
        if wanted & reader_mod.topics(text) and len(named) == 1:
            return next(iter(named))
    return None


def score(panel, size, dataset, d_data, base, reader_mod, review):
    counts = Counter()
    checks = {(i, j): ok for i, j, ok in d_data["checks"]}
    failures = {(i, j): why for i, j, why in d_data["failures"]}
    for i, (msgs, events, detail, note, targets) in enumerate(dataset):
        records = d_data["records"].get(str(i))
        journal = d_data["journal"].get(str(i), [])
        venue_of = {reader_mod.digest(dict(zip(reader_mod.FIELDS, e)))[:16]: e[0] for e in events}
        rows = base[i]["rows"]
        counts["base_superseded"] += base[i]["superseded"]
        for j, (gold, start) in enumerate(gold_runs(targets)):
            counts["turns"] += 1
            row = rows[j]
            # W, current flow
            counts["base_kept"] += row["stored"]
            counts["base_refused"] += not row["stored"]
            counts["base_may_disagree"] += row["disagree"]
            counts["base_packet_over_budget"] += row["packet_tokens"] > BUDGET
            counts["base_max_packet_tokens"] = max(counts["base_max_packet_tokens"], row["packet_tokens"])
            # W, D
            counts["d_correct_state"] += bool(checks.get((i, j)))
            why = failures.get((i, j), "")
            counts["d_unsupported"] += why == "unsupported"
            counts["d_changed_origin"] += why == "changed origin"
            counts["d_unavailable"] += records is None
            proof = records[j][1] if records else None
            d_venue = venue_of.get(proof["event"]) if proof else None
            entry = journal[j] if j < len(journal) else {}
            counts["d_false_association"] += bool(proof) and d_venue != (gold[0] if gold else None)
            if gold is None:
                counts["gold_none"] += 1
                counts["d_correct_abstention"] += records is not None and proof is None
                counts["d_pending_kept"] += bool(entry.get("candidates"))
            else:
                counts["gold_set"] += 1
                counts["d_correct_binding"] += d_venue == gold[0]
                # R, current flow: the message that set the current gold, by search order within the conversation
                order = row["order"]
                for k in (1, 3, 5):
                    counts[f"base_recall_at_{k}"] += start in order[:k]
                counts["base_gold_in_packet"] += start in row["shown"]
            # distractors inside the packet / D's answer
            others = {e[0] for e in events} - ({gold[0]} if gold else set())
            counts["base_distractor_lines"] += sum(1 for t in row["shown"] if venues_in(msgs[t], events) & others)
            d_lines = [p for p in ([proof] if proof else []) + entry.get("candidates", []) if p]
            counts["d_distractor_lines"] += sum(1 for p in d_lines if venue_of.get(p["event"]) in others)
            # answer level: D against the latest-wins proxy
            proxy = proxy_answer(msgs, events, detail, j, reader_mod)
            truth = gold[0] if gold else None
            counts["proxy_correct"] += proxy == truth
            counts["proxy_named"] += proxy is not None
            counts["proxy_named_right"] += proxy is not None and proxy == truth
            counts["d_correct_answer"] += records is not None and d_venue == truth
            d_ok, p_ok = records is not None and d_venue == truth, proxy == truth
            counts["d_wins"] += d_ok and not p_ok
            counts["d_losses"] += p_ok and not d_ok
            if review is not None:
                shown_d = d_venue or ("pending" if entry.get("candidates") else "none")
                review.append(dict(panel=panel, group=size, conversation=i, turn=j, messages=msgs[:j + 1],
                                   detail=detail, d=shown_d, proxy=proxy or "none", agree=shown_d == (proxy or "none")))
    return counts


def review_packet(items):
    rng = random.Random(REVIEW_SEED)
    disagree = [x for x in items if not x["agree"]]
    agree = [x for x in items if x["agree"]]
    sample = rng.sample(agree, min(len(agree), max(10, round(0.2 * len(agree)))))
    chosen = disagree + sample
    rng.shuffle(chosen)
    packet, key = [], []
    for n, x in enumerate(chosen):
        flip = rng.random() < 0.5
        a, b = (x["proxy"], x["d"]) if flip else (x["d"], x["proxy"])
        packet.append(dict(case=n, detail=x["detail"], messages=x["messages"],
                           question="What is the detail attached to now? (a venue, none, or pending)",
                           answer_a=a, answer_b=b))
        key.append(dict(case=n, a="proxy" if flip else "D", b="D" if flip else "proxy", panel=x["panel"],
                        conversation=x["conversation"], turn=x["turn"], agree=x["agree"]))
    return packet, key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--review-packet", type=Path)
    parser.add_argument("--review-key", type=Path)
    args = parser.parse_args(argv)
    parity = _setup()
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory(prefix="mam_beta1_ref_") as tmp:
        parity.materialize(Path(tmp))
        s116, _, reader_mod = parity.load(Path(tmp))
        from src.infinito3.adaptive_context import PRETOKEN

        def count_tokens(text):
            return len(PRETOKEN.findall(text))

        archives = {}
        for panel in ("multi", "single", "dual"):
            path = args.artifacts / f"trial16-{panel}" / "s116.json"
            _, runs, _ = json.loads(path.read_bytes())
            archives[panel] = runs
        report, review = {}, [] if args.review_packet else None
        for panel, size, dataset in conversations(s116):
            base = baseline(dataset, reader_mod, count_tokens)
            for r in range(3):
                data = archives[panel][r]["D"]["data"]
                d_data = data if size is None else data["groups"][size]
                counts = score(panel, size, dataset, d_data, base, reader_mod, review if r == 0 else None)
                key = f"{panel}/pass{r + 1}"
                merged = report.setdefault(key, Counter())
                top = max(merged["base_max_packet_tokens"], counts.pop("base_max_packet_tokens", 0))
                merged.update(counts)  # sums the counts of a panel's groups...
                merged["base_max_packet_tokens"] = top  # ...but a maximum is a maximum, not a sum
        report = {k: dict(sorted(v.items())) for k, v in report.items()}
    text = json.dumps(dict(protocol="docs/MAM_BETA1_PROTOCOL_2026-12-19.md", data="synthetic", budget=BUDGET,
                           results=report), indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    if review is not None:
        packet, key = review_packet(review)
        args.review_packet.write_text(json.dumps(packet, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.review_key:
            args.review_key.write_text(json.dumps(key, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
