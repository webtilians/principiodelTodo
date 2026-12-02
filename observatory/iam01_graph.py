"""IAM static shared-mention extraction and bounded restart propagation.

No generator/gold/model/network imports. Shared mention is an inferred association,
not identity, entailment or causality. Homonyms intentionally remain a limitation.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import re
import unicodedata

from observatory.iam01_contracts import Edge, Store, edge_active


@dataclass(frozen=True)
class Mention:
    source: str
    start: int
    end: int
    text: str


def validate_mentions(record, spans):
    """Strict adapter boundary for future extractor outputs, no invented spans."""
    found = []
    for span in spans:
        if (span.source != record.id or type(span.start) is not int or type(span.end) is not int
                or not 0 <= span.start < span.end <= len(record.text)
                or record.text[span.start:span.end] != span.text or not span.text.strip()):
            raise ValueError('unsupported mention')
        if span not in found:
            found.append(span)
    return tuple(found)


def quoted_mentions(record):
    spans = [Mention(record.id, m.start(1), m.end(1), m.group(1))
             for m in re.finditer(r'«([^«»\n]+)»', record.text)]
    return validate_mentions(record, spans)


def extract(store: Store, access_now, at: date):
    """Extract at the query's snapshot/time, with endpoints as full provenance.

    Returns candidate edges only; does not mutate Store or cache private text.
    The caller may construct a separate synthetic Store with these edges.
    """
    access = access_now()
    groups = defaultdict(set)
    for key, record in sorted(store.records.items()):
        if record.kind != 'original' or record.origin == 'hypothesis' or not store.visible(key, access, at):
            continue
        for mention in quoted_mentions(record):
            normalized = unicodedata.normalize('NFKC', mention.text).casefold().strip()
            groups[(record.account, record.space, normalized)].add(key)
    pairs = set()
    for members in groups.values():
        for source in members:
            for target in members:
                if source != target:
                    pairs.add((source, target))
    if access_now() != access:
        raise PermissionError('authorization changed during extraction')
    return tuple(Edge(a, b, (a, b), weight=1.0, origin='inferred', relation='SHARED_MENTION')
                 for a, b in sorted(pairs))


def propagate(store: Store, starts, access_now, at: date, *, hops=3,
              max_nodes=256, max_edges=1024, degree=16):
    """Finite personalized restart walk (alpha=.15); not converged PageRank.

    At most three transitions from up to 16 seeds. Unique graph edges counted
    separately from transitions. Permission changes invalidate the whole result.
    """
    if (hops not in (0, 1, 2, 3) or not 1 <= max_nodes <= 256 or
            not 0 <= max_edges <= 1024 or not 1 <= degree <= 16):
        raise ValueError('invalid propagation bounds')
    access = access_now()

    def permitted(key):
        return (store.visible(key, access, at) and
                store.records[key].kind == 'original' and
                store.records[key].origin != 'hypothesis')

    seeds = []
    for key in starts:
        if len(seeds) >= min(16, max_nodes):
            break
        if key not in seeds and permitted(key):
            seeds.append(key)
    if not seeds:
        return {'scores': {}, 'routes': {}, 'edges': [], 'transitions': 0, 'mass': []}
    initial = {key: 1 / len(seeds) for key in seeds}
    scores = dict(initial)
    routes = {key: (key,) for key in seeds}
    selected, transitions, mass = set(), 0, []
    # Topology is fixed throughout a query; no relevance feedback is written.
    adjacency = defaultdict(list)
    for edge in store.edges:
        if (edge.origin != 'hypothesis' and edge_active(edge, at) and
                all(permitted(k) for k in (edge.source, edge.target, *edge.supports))):
            adjacency[edge.source].append(edge)
    for _ in range(hops):
        if access_now() != access:
            raise PermissionError('authorization changed during propagation')
        following = {key: 0.15 * value for key, value in initial.items()}
        for source in sorted(scores, key=lambda k: (-scores[k], k)):
            # Deduplicate endpoints: repeated extractor outputs cannot amplify mass.
            unique = {}
            for edge in sorted(adjacency[source], key=lambda e: (-e.weight, e.target)):
                unique.setdefault(edge.target, edge)
            outgoing = []
            for edge in list(unique.values())[:degree]:
                key = (edge.source, edge.target)
                if key not in selected and len(selected) >= max_edges:
                    continue
                if edge.target not in routes and len(routes) >= max_nodes:
                    continue
                selected.add(key)
                routes.setdefault(edge.target, (*routes[source], edge.target))
                outgoing.append(edge)
            amount = 0.85 * scores[source]
            if not outgoing:
                for key, value in initial.items():
                    following[key] = following.get(key, 0) + amount * value
            else:
                scale = max(e.weight for e in outgoing)
                total = sum(e.weight / scale for e in outgoing)
                for edge in outgoing:
                    following[edge.target] = following.get(edge.target, 0) + amount * (edge.weight / scale) / total
                    transitions += 1
        scores = following
        mass.append(sum(scores.values()))
    if access_now() != access:
        raise PermissionError('authorization changed at output')
    return {'scores': dict(sorted(scores.items(), key=lambda p: (-p[1], p[0]))),
            'routes': routes, 'edges': sorted(selected), 'transitions': transitions, 'mass': mass}


def graph_packet(store, baseline, access_now, at, *, budget=1024, hops=3):
    """G / I-H packet from a baseline ranking, never evaluator seeds or gold.

    75% structural cap then global fill. Caller supplies the same authorized R
    result/budget; missing usable graph returns its canonical packet unchanged.
    I hierarchy and I-S are not implemented here.
    """
    from observatory.iam01_contracts import packet
    from observatory.m3_local_labels import Filler, Memory, render
    if budget < 0:
        raise ValueError('negative budget')
    access = access_now()
    ranking = baseline['trace']['ranking']
    # Do not silently hide a leaked or stale candidate list from the baseline.
    if any(not store.visible(k, access, at) for k in ranking):
        raise PermissionError('baseline ranking no longer authorized')
    spread = propagate(store, ranking[:16], access_now, at, hops=hops)
    if not spread['edges']:
        result = packet(store, ranking, access, at, budget)
    else:
        content = {key: Memory(key, r.day, f'[{key}] ({r.day}) [{r.origin}] {r.text}')
                   for key, r in store.records.items()
                   if r.kind == 'original' and store.visible(key, access, at)}
        fill = Filler(content, budget)
        for key in spread['scores']:
            fill.add(key, 'association', int(budget * .75))
        for key in ranking:
            fill.add(key, 'global-reserve')
        chosen = fill.packet(scored=len(spread['scores']))
        result = {'ids':chosen.ids, 'text':render(chosen, content),
                  'tokens':chosen.tokens, 'routes':chosen.routes}
    if access_now() != access:
        raise PermissionError('authorization changed at packet output')
    result['propagation'] = spread
    return result
