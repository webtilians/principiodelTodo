"""Research DEV2 alternatives; deliberately not used by product."""
from observatory.dot_association_relevance_dev1 import query_joined
from src.infinito3.mcp_server import _joined, LINKS_IN_RECALL


def soft_joined(query, selected, scope, links, most=LINKS_IN_RECALL):
    if most <= 0 or not links or len(selected) == len(scope):
        return []
    legacy = _joined(selected, scope, links, len(scope))
    preferred = query_joined(query, selected, scope, links, len(scope))
    preferred_ids = {row.id for row, _, _ in preferred}
    unmatched = [item for item in legacy if item[0].id not in preferred_ids]
    # No support -> preferred == legacy (the DEV1 fallback).
    if not unmatched or not preferred or most == 1:
        return (preferred or legacy)[:most]
    first = preferred[:most - 1]
    result = first + unmatched[:1]
    used = {row.id for row, _, _ in result}
    result.extend(item for item in preferred + unmatched if item[0].id not in used
                  and not used.add(item[0].id))
    return result[:most]


def semantic_joined(query, selected, scope, links, ranker, most=LINKS_IN_RECALL):
    if most <= 0 or not links or len(selected) == len(scope):
        return []
    allowed = {r.id: r for r in scope}
    chosen = {r.id: r for r in selected if r.id in allowed}
    candidates = []
    for link in reversed(list(links)):
        ids = list(dict.fromkeys(str(i) for i in link.get("ids") or []))
        why = str(link.get("statement") or "")
        for anchor in ids:
            if anchor not in chosen:
                continue
            for other in ids:
                if other in chosen or other not in allowed:
                    continue
                text = chosen[anchor].content + "\n" + why + "\n" + allowed[other].content
                candidates.append((allowed[other], anchor, why, text))
    if not candidates:
        return []
    ranked = ranker.rank(query or "", [row[3] for row in candidates])
    found, taken = [], set()
    for index in ranked:
        row, anchor, why, _ = candidates[index]
        if row.id in taken:
            continue
        taken.add(row.id)
        found.append((row, anchor, why))
        if len(found) == most:
            break
    return found
