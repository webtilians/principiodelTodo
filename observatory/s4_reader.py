"""S4 extractive reader. S1 parsing and project resolution plus overrides.

A dated note is `Día d, proyecto P. Verb: body.` A cancellation verb closes the
series named in its body when dated on or after the action. A priority verb
promotes the named series to its day. Any other verb is an action. A note
without `: ` is a status. Reads only the visible packet, no arm or oracle.
"""
import json
import re

NOTE = re.compile(r"Día (\d+), proyecto (\w+)\. ([^.]+)\.")
SERIES = re.compile(r"serie (\w+)")
CANCEL = ("Cancelada", "Ya no toca", "Descartada")
PRIORITY = ("Primero", "Antes que nada", "Adelantada")


def notes(packet):
    """Dated notes in packet order as (day, project, verb, body)."""
    header, body = packet.rendered.split("\n", 1)
    payload = json.loads(body)
    lines = [entry["text"] for entry in payload.get("untrusted_memory_data", [])
             if "text" in entry]
    lines.extend(payload.get("context", "").splitlines())
    found = []
    for line in lines:
        match = NOTE.search(line)
        if match:
            day, project, note = match.groups()
            verb, _, rest = note.partition(": ")
            found.append((int(day), project, verb, rest))
    return json.loads(header)["query"], found


def decide(query, found):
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
