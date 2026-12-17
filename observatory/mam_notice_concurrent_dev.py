"""DEV stress test of the single-winner rule; all extra notices are fictional.

Both notices have the same authority by construction. Same effective slot
is required; a later effective slot changes the state, not the past.
A supplied correction link only overrides within an eligible route/layer/slot.
"""
from collections import Counter
from dataclasses import replace

from observatory.mam_service_layer_transfer_dev import ROWS

BASE = next(n for n in ROWS if n.rid == "apr29-avant")
OTHER = replace(BASE, rid="fictional-road", published="04-30", value="transbordo-carretera",
                source="synthetic:road", body="Control ficticio: a mediodía sigue el transbordo.")
AGREE = replace(OTHER, rid="fictional-confirm", value=BASE.value, source="synthetic:agree")
WRONG = replace(OTHER, scopes=("avant-granada-via-sevilla",))
LATER_EFFECT = replace(OTHER, effective="04-30 14:00")
EARLIER_PUBLICATION = replace(OTHER, published="04-28")
OTHER_LAYER = replace(OTHER, layer="programa")
DECORATIVE = replace(OTHER, value="programa-repuesto")
KNOWN_EXCLUSIVE = frozenset(("directo-anunciado", "transbordo-carretera"))

# Each row sets: notices, visible cutoff, target slot, trusted correction edges,
# expected state and the set of cited witnesses. No free-text edge extraction.
CASES = (
    ((BASE, OTHER), "04-30", "04-30 12:00", (), "conflict", {BASE.rid, OTHER.rid}),
    ((BASE, OTHER), "04-29", "04-30 12:00", (), BASE.value, {BASE.rid}),
    ((BASE, OTHER), "04-30", "04-30 12:00", ((OTHER.rid, BASE.rid),), OTHER.value, {OTHER.rid}),
    ((BASE, AGREE), "04-30", "04-30 12:00", (), BASE.value, {AGREE.rid}),
    ((BASE, WRONG), "04-30", "04-30 12:00", ((OTHER.rid, BASE.rid),), BASE.value, {BASE.rid}),
    ((BASE, LATER_EFFECT), "04-30", "04-30 12:00", (), BASE.value, {BASE.rid}),
    ((BASE, LATER_EFFECT), "04-30", "04-30 14:00", (), OTHER.value, {OTHER.rid}),
    ((BASE, EARLIER_PUBLICATION), "04-30", "04-30 12:00", ((OTHER.rid, BASE.rid),),
     "conflict", {BASE.rid, OTHER.rid}),
    ((BASE, OTHER_LAYER), "04-30", "04-30 12:00", ((OTHER.rid, BASE.rid),), BASE.value, {BASE.rid}),
    ((BASE, DECORATIVE), "04-30", "04-30 12:00", (), "unknown", set()),
    ((BASE,), "04-28", "04-30 12:00", (), "unknown", set()),
)


def decide(rows, cutoff, target, corrections, *, conflict_aware):
    visible = [r for r in rows if r.published <= cutoff and r.effective <= target and
               r.layer == "modalidad" and "avant-sevilla" in r.scopes]
    if not visible:
        return "unknown", set()
    order = lambda r: (r.effective, r.published, r.rid)
    latest = max(visible, key=order)
    if not conflict_aware:
        return latest.value, {latest.rid}
    peers = {r.rid: r for r in visible if r.effective == latest.effective}
    replaced = {old for new, old in corrections if new in peers and old in peers and
                peers[new].published > peers[old].published and peers[new].value in KNOWN_EXCLUSIVE}
    survivors = [row for rid, row in peers.items() if rid not in replaced]
    values = {row.value for row in survivors}
    if not values <= KNOWN_EXCLUSIVE:
        return "unknown", set()
    if len(values) == 1:
        chosen = max(survivors, key=order)
        return chosen.value, {chosen.rid}
    return "conflict", {max((r for r in survivors if r.value == v), key=order).rid for v in values}


def evaluate():
    out = Counter()
    for rows, cutoff, target, edges, value, witnesses in CASES:
        for order in (rows, tuple(reversed(rows))):
            for name, aware in (("latest", False), ("guarded", True)):
                state, ids = decide(order, cutoff, target, edges, conflict_aware=aware)
                assert len(ids) <= 2
                out[name] += (state, ids) == (value, witnesses)
                out[f"{name}-conflicts"] += state == "conflict"
    return out


if __name__ == "__main__":
    print(dict(evaluate()))
