"""A DEV2 provenance control; builds no production index and derives no links."""
from collections import Counter
from dataclasses import dataclass, replace
import json


@dataclass(frozen=True)
class Notice:
    rid: str
    value: str = "aplazado"
    scope: str = "acto"
    known: int = 1
    parent: str = ""
    is_root: bool = True


a, b = Notice("a"), Notice("b")
p = Notice("p", parent="a", is_root=False)
q = Notice("q", parent="a", is_root=False)
t = Notice("t", parent="p", is_root=False)
other = replace(b, value="confirmado")
# Each flat label is specified independently of the traversal under test.
CASES = (
    ("root+copy", (a, p), ("a", "p"), {"a": "a", "p": "a"}, "one_origin", {"a"}),
    ("siblings", (a, p, q), ("p", "q"), {"p": "a", "q": "a"}, "one_origin", {"p"}),
    ("chain", (a, p, t), ("p", "t"), {"p": "a", "t": "a"}, "one_origin", {"p"}),
    ("two_roots", (a, b), ("a", "b"), {"a": "a", "b": "b"}, "corroborated", {"a", "b"}),
    ("root+independent_copy", (a, b, replace(q, parent="b")), ("a", "q"),
     {"a": "a", "q": "b"}, "corroborated", {"a", "q"}),
    ("missing", (p, q), ("p", "q"), {}, "origin_unknown", {"p"}),
    ("future", (replace(a, known=3), p, q), ("p", "q"), {}, "origin_unknown", {"p"}),
    ("other_scope", (replace(a, scope="otro"), p, q), ("p", "q"), {}, "origin_unknown", {"p"}),
    ("untagged", (a, replace(q, parent="")), ("a", "q"), {"a": "a"}, "origin_unknown", {"a"}),
    ("conflict", (a, other, p), ("b", "p"), {"b": "b", "p": "a"}, "conflict", {"b", "p"}),
    ("different_value_parent", (a, other, replace(q, parent="b")), ("a", "q"),
     {"a": "a"}, "origin_unknown", {"a"}),
    ("cycle", (replace(p, parent="q"), replace(q, parent="p")), ("p", "q"),
     {}, "origin_unknown", {"p"}),
    ("no_visible", (replace(a, known=3),), ("a",), {}, "unknown", set()),
)


def origins_report(rows, candidates, labels, *, arm, cutoff=2):
    visible = {r.rid: r for r in rows if r.scope == "acto" and r.known <= cutoff}
    facts = [visible[k] for k in sorted(candidates) if k in visible]
    if not facts:
        return "unknown", set()
    values = {}
    for fact in facts:
        values.setdefault(fact.value, fact.rid)
    if len(values) > 1:
        return "conflict", set(values.values())

    def root(fact):
        if arm == "record":
            return fact.rid
        if arm == "flat":
            return labels.get(fact.rid)
        current, seen = fact, set()
        while current.rid not in seen:
            if current.is_root:
                return current.rid
            seen.add(current.rid)
            parent = visible.get(current.parent)
            if parent is None or parent.value != fact.value:
                return None
            if arm == "direct":
                return parent.rid
            current = parent
        return None

    witnesses = {}
    unresolved = False
    for fact in facts:
        origin = root(fact)
        if origin is None:
            unresolved = True
        else:
            witnesses.setdefault(origin, fact.rid)
    if len(witnesses) >= 2:
        return "corroborated", set(witnesses.values())
    if unresolved:
        return "origin_unknown", set(witnesses.values()) or {facts[0].rid}
    return "one_origin", set(witnesses.values())


def evaluate():
    arm_names = ("record", "direct", "root", "flat")
    totals = {arm: Counter(exact=0, false_corroboration=0) for arm in arm_names}
    for _, rows, candidates, labels, status, witnesses in CASES:
        for order in (rows, tuple(reversed(rows))):
            for arm in arm_names:
                actual, ids = origins_report(order, candidates, labels, arm=arm)
                # Same maximum number of citation IDs, not a byte or latency test.
                assert ids <= set(candidates) and len(ids) <= 2
                totals[arm]["exact"] += (actual, ids) == (status, witnesses)
                totals[arm]["false_corroboration"] += actual == "corroborated" and status != actual
    return {"cases": len(CASES), "evaluations_per_arm": 2 * len(CASES), "arms": totals}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
