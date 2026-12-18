"""S5 extractive reader: the S4 reader with three more cancellation and three more
priority verbs for the new wording. Reads only the visible packet, no arm or oracle.
"""
import re

from observatory import s4_reader
from observatory.s4_reader import NOTE, SERIES, notes

NEW_CANCEL = ("Anulada", "Ya no hace falta", "Suspendida")
NEW_PRIORITY = ("Urgente", "Lo primero ahora", "Pasa delante")
CANCEL = s4_reader.CANCEL + NEW_CANCEL
PRIORITY = s4_reader.PRIORITY + NEW_PRIORITY
assert NOTE and SERIES


def decide(query, found):
    """S4's decision rule with the extended verb sets."""
    words = set(re.findall(r"\w+", query.casefold()))
    named = {p for _, p, _, _ in found if p.casefold() in words}
    if not named and found:
        last = max(d for d, _, _, _ in found)
        named = {p for d, p, _, _ in found if d == last}
    if len(named) != 1:
        return "ACLARAR"
    (project,) = named
    actions, closed, promoted = [], {}, {}
    for day, p, verb, rest in found:
        if p != project or not rest:
            continue
        match = SERIES.search(rest)
        key = match.group(1) if match else rest
        if verb in CANCEL:
            closed[key] = max(closed.get(key, -1), day)
        elif verb in PRIORITY:
            promoted[key] = max(promoted.get(key, -1), day)
        else:
            actions.append((day, key, rest))
    open_ = [(max(day, promoted.get(key, -1)), rest) for day, key, rest in actions
             if closed.get(key, -1) < day]
    return max(open_)[1] if open_ else "ACLARAR"


def read(packet):
    query, found = notes(packet)
    return dict(action=decide(query, found), citations=list(packet.ids))
