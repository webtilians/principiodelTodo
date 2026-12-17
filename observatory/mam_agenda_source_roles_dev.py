"""Public-source date-role replay for DEV2. Scope and roles are supplied by
the fixture: this is a policy probe, not a document classifier or retrieval
benchmark. Receipt days are simulated snapshots, not publication claims.
"""
from collections import Counter
from dataclasses import dataclass
import json

CORUNA = ("https://www.coruna.gal/cultura/es/agenda/historico/detalle-asset/"
          "aplazamiento-concierto-camela-tour-2026/suceso/1453919187592?argIdioma=es")
ICAL = "https://www.coruna.gal/agenda-ical/es?argIdioma=es"
MAR = "https://marenostrumfuengirola.com/eventos/pablo-lopez/"
DIAL_OLD = ("https://www.cadenadial.com/2026/"
            "aplazado-al-29-de-enero-el-escenario-dial-de-ana-guerra-en-sonseca-toledo-467516.html")
DIAL_NEW = ("https://www.cadenadial.com/2026/"
            "ana-guerra-cerrara-su-gira-escenario-dial-por-castilla-la-mancha-con-un-concierto-en-sonseca-471855.html")


@dataclass(frozen=True)
class Evidence:
    scope: str
    receipt: int
    # Comparable publication revision; 0 means no verified revision order.
    published: int
    role: str
    value: str | None
    source: str
    proof: str


@dataclass(frozen=True)
class Query:
    scope: str
    known_at: int
    expected: str


ROWS = (
    Evidence("camela", 1, 0, "agenda-field", "2026-11-27", CORUNA, "Cuándo"),
    Evidence("camela", 1, 0, "agenda-field", "2026-12-31", CORUNA, "Cuándo"),
    Evidence("camela", 1, 0, "agenda-field", "2026-12-31", ICAL, "DTEND/DTADHOC, mismo UID"),
    Evidence("camela", 1, 0, "history", "2026-11-27", CORUNA, "programación inicial en el comunicado"),
    Evidence("camela", 1, 0, "pending", None, CORUNA, "aplazado a 2027, nueva fecha por anunciar"),
    Evidence("camela", 1, 0, "refund", "2026-12-10", CORUNA, "fin del primer plazo de devolución"),
    Evidence("pablo", 1, 0, "asserted-occurrence", "2026-07-30", MAR, "cabecera"),
    Evidence("pablo", 1, 0, "asserted-occurrence", "2026-07-03", MAR, "descripción"),
    Evidence("sonseca", 1, 1, "history", "2026-10-30", DIAL_OLD, "fecha original"),
    Evidence("sonseca", 1, 1, "asserted-occurrence", "2027-01-29", DIAL_OLD, "captura del anuncio de octubre"),
    Evidence("sonseca", 2, 2, "asserted-occurrence", "2027-01-22", DIAL_NEW, "anuncio del productor del 14/12"),
    # Same frozen old excerpt rediscovered after the newer announcement.
    Evidence("sonseca", 3, 1, "asserted-occurrence", "2027-01-29", DIAL_OLD, "relectura del extracto de octubre"),
)
QUERIES = (
    Query("camela", 1, "pending"),
    Query("pablo", 1, "conflict"),
    Query("sonseca", 1, "2027-01-29"),
    Query("sonseca", 2, "2027-01-22"),
    Query("sonseca", 3, "2027-01-22"),
)
ASSERTIONS = {"pending", "asserted-occurrence"}


def _visible(query, rows):
    return [r for r in rows if r.scope == query.scope and r.receipt <= query.known_at]


def chronological(rows):
    return max((r.value for r in rows if r.value), default="unknown")


def last_seen(rows):
    if not rows:
        return "unknown"
    return max(enumerate(rows), key=lambda r: (r[1].receipt, r[0]))[1].value or "pending"


def typed(rows):
    """Eligible, source-scoped claims only. Undated competing claims stay visible.

    'published' is a trusted order within a comparable same-authority series,
    not a timestamp scraped from mutable page metadata.
    """
    claims = [r for r in rows if r.role in ASSERTIONS]
    highest = max((r.published for r in claims), default=0)
    active = tuple(r for r in claims if r.published in (0, highest))
    values = {r.value for r in active}
    if not values:
        return "unknown", active
    if len(values) > 1:
        return "conflict", active
    return next(iter(values)) or "pending", active


def evaluate(rows=ROWS):
    out = {}
    for q in QUERIES:
        visible = _visible(q, rows)
        result, active = typed(visible)
        out[q.scope, q.known_at] = (q.expected, chronological(visible), last_seen(visible), result, active)
    return out


if __name__ == "__main__":
    out = evaluate()
    counts = Counter()
    for (scope, known), (gold, calendar, latest, roles, active) in out.items():
        for key, result in zip(("calendar_max", "last_ingested", "typed_roles"), (calendar, latest, roles)):
            counts[key] += result == gold
        print(json.dumps(dict(scope=scope, known=known, expected=gold, calendar=calendar,
                              latest=latest, typed=roles, sources=[r.source for r in active])))
    print(dict(counts))
