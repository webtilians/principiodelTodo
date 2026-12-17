"""Finite applicability windows, not a stream of state transitions.

Synthetic authorizations and explicit half-open windows [start, stop).
Single subject/layer target. Only active certified equal-authority notices
can conflict. A supplied correction replaces only inside its own window.
"""
from collections import Counter
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Window:
    rid: str
    start: int
    stop: int
    known: int
    value: str
    scope: tuple[str, str] = ("pilot", "delivery")


A = Window("a", 9, 14, 1, "digital")
B = Window("b", 11, 13, 2, "paper")
C = Window("c", 14, 16, 2, "paper")
SAME = replace(B, value="digital")
TEAM = replace(B, scope=("other-pilot", "delivery"))
PREDICATE = replace(B, scope=("pilot", "signature"))
EMPTY = replace(B, stop=11)

# Time is an ordinal hour on one fictional day; known is a separate ordinal.
# Expected exact witnesses; run all rows in both input orders.
CASES = (
    ((A, B), 2, 10, (), ("digital", {"a"})),
    ((A, B), 2, 11, (), ("conflict", {"a", "b"})),
    ((A, B), 2, 12, (), ("conflict", {"a", "b"})),
    ((A, B), 2, 13, (), ("digital", {"a"})),
    ((A, C), 2, 14, (), ("paper", {"c"})),
    ((A, SAME), 2, 12, (), ("digital", {"b"})),
    ((A, TEAM), 2, 12, (), ("digital", {"a"})),
    ((A, PREDICATE), 2, 12, (), ("digital", {"a"})),
    ((A, B), 1, 12, (), ("digital", {"a"})),
    ((A, B), 2, 12, (("b", "a"),), ("paper", {"b"})),
    ((A, B), 2, 13, (("b", "a"),), ("digital", {"a"})),
    ((A, B), 2, 12, (("a", "b"),), ("conflict", {"a", "b"})),
    ((A, EMPTY), 2, 11, (), ("digital", {"a"})),
    ((A, C), 2, 17, (), ("unknown", set())),
)


def decide(rows, cutoff, hour, edges, *, same_start):
    active = {r.rid: r for r in rows if r.scope == A.scope and
              r.known <= cutoff and r.start <= hour < r.stop}
    ranking = lambda r: (r.start, r.known, r.rid)
    if not active:
        return "unknown", set()
    if same_start:
        start = max(r.start for r in active.values())
        active = {rid: r for rid, r in active.items() if r.start == start}
    replaced = {old for new, old in edges if new in active and old in active and
                active[new].known > active[old].known}
    left = [r for rid, r in active.items() if rid not in replaced]
    values = {r.value for r in left}
    if not values <= {"digital", "paper"}:
        return "unknown", set()
    if len(values) == 1:
        chosen = max(left, key=ranking)
        return chosen.value, {chosen.rid}
    return "conflict", {max((r for r in left if r.value == v), key=ranking).rid for v in values}


def evaluate():
    out = Counter()
    for rows, cutoff, hour, edges, expected in CASES:
        for order in (rows, tuple(reversed(rows))):
            for name, strict in (("same_start", True), ("active_overlap", False)):
                actual = decide(order, cutoff, hour, edges, same_start=strict)
                assert len(actual[1]) <= 2
                out[name] += actual == expected
                out[f"{name}_conflicts"] += actual[0] == "conflict"
    return out


if __name__ == "__main__":
    print(dict(evaluate()))
