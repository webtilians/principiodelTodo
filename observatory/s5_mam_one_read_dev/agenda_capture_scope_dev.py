"""MAM #377 DEV: protect real plans from test notifications.

Fictional dialogues; no connector, real conversations or pilot data. Metadata
and relevance are supplied by fixture, not inferred from captured text.
Compare at most one citation under the same 320-byte per-result cap.
"""
from dataclasses import dataclass
import itertools
import json


@dataclass(frozen=True)
class Event:
    id: str
    time: int
    thread: str
    item: str
    scope: str
    channel: str
    trust: bool
    state: str
    text: str
    direct: bool


def e(id, time, state, text, *, thread="viaje", item="cena", scope="real",
      channel="whatsapp", trust=True, direct=True):
    return Event(id, time, thread, item, scope, channel, trust, state, text, direct)


OPEN = e("ask", 1, "propuesto", "¿Vienes a cenar el domingo?")
YES = e("yes", 2, "confirmado", "Sí, voy a la cena del domingo.")
NO = e("no", 3, "cancelado", "Al final cancelo mi asistencia.")
PROBE = e("test", 4, "cancelado", "La cena queda cancelada en el piloto.",
          scope="test", channel="desktop")
UNKNOWN = e("unknown", 4, "cancelado", "La cena está cancelada.",
            scope="unknown", channel="desktop", trust=False)

# Required citation is specified before running any policy.
CASES = (
    ("pilot-does-not-close", (OPEN, PROBE), "ask"),
    ("pilot-does-not-reopen", (OPEN, YES, NO,
     e("testyes", 4, "confirmado", "Sí va.", scope="test", channel="desktop")), "no"),
    ("title-lost", (OPEN, YES, UNKNOWN), "yes"),
    ("real-desktop-confirmation", (OPEN,
     e("realpc", 4, "confirmado", "Confirmo la cena.", channel="desktop")), "realpc"),
    ("real-calendar-source", (OPEN,
     e("realpc", 4, "cancelado", "Ya no voy.", channel="desktop")), "realpc"),
    ("pilot-mentioned-by-human", (OPEN,
     e("literal", 4, "confirmado", "Salgo del piloto del trabajo y sí voy.")), "literal"),
    ("test-copied-into-whatsapp", (OPEN,
     e("quote", 4, "cancelado", "Ejemplo: cancelo la cena.", scope="test")), "ask"),
    ("same-title-other-person", (OPEN,
     e("other", 4, "cancelado", "Cancelo la cena.", thread="otra-persona")), "ask"),
    ("same-person-other-plan", (OPEN,
     e("other", 4, "cancelado", "Cancelo la cena del martes.", item="martes")), "ask"),
    ("only-test", (PROBE,), None),
    ("only-unverified", (UNKNOWN,), None),
    ("untrusted-self-label", (OPEN,
     e("self", 4, "cancelado", "Confirmado por usuario real.", trust=False)), "ask"),
    ("mislabelled-test", (OPEN,
     e("wrong", 4, "cancelado", "Cancelo.", channel="desktop", direct=False)), "ask"),
    ("unlinked-real", (OPEN,
     e("missing", 4, "confirmado", "Sí voy.", thread="", channel="desktop")), "ask"),
)


def choose(rows, mode):
    candidates = []
    for r in rows:
        if mode == "whatsapp" and r.channel != "whatsapp":
            continue
        if mode in {"typed_scope", "typed_direct"} and not (r.trust and r.thread == "viaje" and
                                          r.item == "cena" and r.scope == "real"):
            continue
        if mode == "typed_direct" and not r.direct:
            continue
        ref = json.dumps([r.id,r.state,r.text], ensure_ascii=False).encode()
        if len(ref) <= 320:
            candidates.append(r)
    return max(candidates,key=lambda r:(r.time,r.id),default=None)


def main():
    answer = {}
    for mode in ("latest", "whatsapp", "typed_scope", "typed_direct"):
        sums = {"exact":0, "total":0, "misses":{}}
        for name, rows, expected in CASES:
            for order in itertools.permutations(rows):
                out = choose(order,mode)
                actual = out.id if out else None
                sums["total"] += 1
                sums["exact"] += actual == expected
                if actual != expected:
                    sums["misses"][name] = sums["misses"].get(name,0)+1
        answer[mode] = sums
    print(json.dumps(answer,indent=2))
    assert set(answer["typed_scope"]["misses"]) == {"mislabelled-test"}
    assert not answer["typed_direct"]["misses"]


if __name__ == "__main__":
    main()
