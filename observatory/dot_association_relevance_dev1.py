"""Research-only one-hop selection. See DOT_ASSOCIATION_RELEVANCE_DEV1.
Not imported by production. No storage or changes to the base selection.
"""
from collections import Counter
import math
import re
import unicodedata

from src.infinito3.mcp_server import LINKS_IN_RECALL, _joined

_STOP = frozenset("""
a al algo ante aqui asi con cual cual(es) cuando cuanto como contra cual
de del desde donde durante e el ella ellos en entre era es esa ese eso esta
este esto estos fue ha hay hasta la las le les lo los me mi mis mucho muy
ni no nos o otra otro para pero por porque que quien se si sin sobre son
su sus te tiene tengo todo tu tus un una unas uno unos ya yo y
a an and are as at be been by can could did do does for from had has have
how i in is it its me my of on or our should that the their them they this
to was were what when where which who will with would you your
""".split())


def terms(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return frozenset(w for w in re.findall(r"[^\W_]+", folded)
                     if len(w) > 2 and w not in _STOP)


def query_joined(query, selected, scope, links, most=LINKS_IN_RECALL):
    """Same one-hop, scope and dedup contract; order/filter by query support.

    In ambiguous cases with no supported anchor retain the legacy behavior.
    A nonmatching candidate can still be useful when the anchor is supported.
    """
    if most <= 0 or not links or len(selected) == len(scope):
        return []
    q = terms(query or "")
    if not q:
        return _joined(selected, scope, links, most)
    allowed = {r.id: r for r in scope}
    chosen = {r.id: r for r in selected if r.id in allowed}
    vocabulary = {i: terms(r.content) & q for i, r in allowed.items()}
    df = Counter(w for words in vocabulary.values() for w in words)
    weights = {w: 1 + math.log((len(allowed) + 1) / (df[w] + 1)) for w in q}

    def score(words):
        # sorted: deterministic accumulation irrespective of hash seed
        return sum(weights[w] for w in sorted(words & q))

    anchor_score = {i: score(vocabulary[i]) for i in chosen}
    candidates = []
    for recency, link in enumerate(reversed(list(links))):
        ids = [str(i) for i in link.get("ids") or []]
        anchors = [i for i in ids if i in chosen]
        if not anchors:
            continue
        anchor = max(anchors, key=lambda i: anchor_score[i])
        why = str(link.get("statement") or "")
        reason_score = score(terms(why))
        for order, other in enumerate(ids):
            if other in chosen or other not in allowed:
                continue
            candidates.append((anchor_score[anchor], score(vocabulary[other]),
                               reason_score, recency, order, other, anchor, why))
    if not any(row[0] > 0 for row in candidates):
        return _joined(selected, scope, links, most)
    found, taken = [], set()
    for a, b, c, recency, order, other, anchor, why in sorted(
            candidates, key=lambda row: (-row[0], -row[1], -row[2], row[3], row[4])):
        if a <= 0 or other in taken:
            continue
        taken.add(other)
        found.append((allowed[other], anchor, why))
        if len(found) == most:
            break
    return found
