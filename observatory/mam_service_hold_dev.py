"""Public schedule versus service-wide pause. Never infer actual operation from a plan."""
from collections import Counter
import re
from datetime import date, datetime

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_agenda_scope_probe_dev import words

CAL = "https://www.diputacionavila.es/docus/cultura/bibliobus/rutas-bibliobus-2026.pdf#page=1"
WEB = "https://www.diputacionavila.es/cultura/bibliobus/"
SERVICE = "bibliobus avila"
# Selected dates and localities, not a reconstruction of every route.
SCHEDULE = (
    ("r1", "becedas", ("2026-11-10", "2026-12-15")),
    ("r2", "tinosillos", ("2026-11-11", "2026-12-16")),
    ("r3", "munana", ("2026-11-12", "2026-12-17")),
)
NOTICE = ("Por problemas técnicos, el Bibliobús de Ávila quedará temporalmente suspendido "
          "a partir del 1 de diciembre de 2026; se espera volver durante el mes de enero de 2027.")
MONTHS = {"noviembre": 11, "diciembre": 12, "enero": 1}
DATE = r"(\d{1,2}) de (noviembre|diciembre|enero) de (20\d\d)"
START = re.compile(r"suspendido a partir del " + DATE)
EXPECTED = re.compile(r"espera volver durante el mes de (enero) de (20\d\d)")
# Both snapshots are simulated availability views; no timestamp for the public notice is inferred.
CASES = (
    ("Bibliobús Ávila Becedas 15 de diciembre de 2026", False, ("planned", ("r1",))),
    ("Bibliobús Ávila Becedas 15 de diciembre de 2026", True, ("suspended", ("r1", "hold"))),
    ("Bibliobús Ávila Tiñosillos 16 de diciembre de 2026", True, ("suspended", ("r2", "hold"))),
    ("Bibliobús Ávila Muñana 17 de diciembre de 2026", True, ("suspended", ("r3", "hold"))),
    ("Bibliobús Ávila Becedas 10 de noviembre de 2026", True, ("planned", ("r1",))),
    ("Bibliobús Ávila Tiñosillos 11 de noviembre de 2026", True, ("planned", ("r2",))),
    ("Bibliobús Ávila Becedas 2 de enero de 2027", True, ("restart-unconfirmed", ("hold",))),
    ("Bibliobús Ávila Muñana 18 de enero de 2027", True, ("restart-unconfirmed", ("hold",))),
    ("Bibliobús Segovia Tiñosillos 16 de diciembre de 2026", True, ("unknown", ())),
    ("Bibliobús Ávila Becedas y Tiñosillos 16 de diciembre de 2026", True, ("unknown", ())),
    ("Bibliobús Ávila Aldea Inventada 16 de diciembre de 2026", True, ("unknown", ())),
    ("Bibliobús Ávila Becedas 12 de diciembre de 2026", True, ("suspended", ("hold",))),
    ("Bibliobús Ávila Becedas 31 de noviembre de 2026", True, ("unknown", ())),
)


def day(match):
    d, m, y = match.groups()
    try:
        return date(int(y), MONTHS[m], int(d))
    except ValueError:
        return None


def decide(text, notice=None, *, scope=SERVICE, role="combined"):
    q = " ".join(words(text))
    parts = re.fullmatch(r"bibliobus avila ([a-z ]+) " + DATE, q)
    if not parts:
        return "unknown", ()
    place, d, m, y = parts.groups()
    try:
        target = date(int(y), MONTHS[m], int(d))
    except ValueError:
        return "unknown", ()
    row = next((r for r in SCHEDULE if r[1] == place), None)
    if not row:
        return "unknown", ()
    plan = (row[0],) if target.isoformat() in row[2] else ()
    if notice and scope == SERVICE and role != "schedule":
        normalized = " ".join(words(notice))
        start, window = START.search(normalized), EXPECTED.search(normalized)
        pause = day(start) if start else None
        if pause and window:
            restart = (int(window[2]), MONTHS[window[1]])
            if pause <= target and (target.year, target.month) < restart:
                return "suspended", (*plan, "hold")
            if restart == (target.year, target.month):
                return "restart-unconfirmed", ("hold",)
    return ("planned", plan) if plan else ("unknown", ())


def evaluate():
    sums = {key: Counter() for key in ("schedule", "combined", "hybrid-evidence")}
    for known in (False, True):
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            texts = [(rid, f"Bibliobús Ávila {place}. Calendario {', '.join(dates)}")
                     for rid, place, dates in SCHEDULE]
            if known:
                texts.append(("hold", NOTICE))
            for rid, text in texts:
                db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, importance=.5,
                                    created_at=datetime(2026, 12, 16), content=text), alone=True)
            for q, visible, expected in CASES:
                if visible != known:
                    continue
                for role in ("schedule", "combined"):
                    actual = decide(q, NOTICE if known else None, role=role)
                    sums[role]["correct"] += actual == expected
                ranked = {r.id for r in db.search(q, top_k=2, record_access=False)}
                sums["hybrid-evidence"]["full"] += set(expected[1]) <= ranked if expected[1] else not ranked
        finally:
            db.close()
    return sums


if __name__ == "__main__":
    print(evaluate())
