"""Small DEV probe: can a local clause supply a date role without an oracle?

The caller still selects one event and source block. Short paraphrases keep
the date and modal expressions; not a whole-page or hybrid retrieval test.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import date
import re

from observatory.mam_es_agenda_transition_dev import MONTHS, explicit_forward


@dataclass(frozen=True)
class Notice:
    key: str
    url: str
    block: str
    year: int | None
    status: str
    value: str | None = None


CORUNA = ("https://www.coruna.gal/cultura/es/agenda/historico/detalle-asset/"
          "aplazamiento-concierto-camela-tour-2026/suceso/1453919187592?argIdioma=es")
BLADES = ("https://www.coruna.gal/web/gl/actualidade/axenda/axenda-eventos/evento/"
          "coruna-sounds-2023-aplazamiento-ruben-blades/suceso/1453838572608?argIdioma=en")
WALKS = "https://imd.sevilla.org/programas-deportivos/circuito-de-paseos-para-adultos-y-mayores/calendario-de-circuitos"
BOOK = ("https://www.sevilla.org/actualidad/noticias/2022/"
        "la-red-municipal-de-bibliotecas-celebra-el-dia-internacional-del-libro-esta-semana-con-una-treintena-de-actividades-culturales-para-todos-los-publicos")
MINUTES = "https://www.coruna.gal/descarga/1453759663189/Acta-6---5-junio-2020.pdf#page=2"
VENUE = "https://marenostrumfuengirola.com/eventos/pablo-lopez/"

KNOWN = (
    Notice("camela", CORUNA, "Calendario municipal: 27/11/2026 y 31/12/2026. "
           "El concierto cambia de fecha y se retrasa a 2027. "
           "Próximamente comunicaremos la nueva fecha.", None, "pending"),
    Notice("fuengirola", VENUE, "La ficha encabeza el concierto con 30/07/2026. "
           "La descripción anuncia la actuación para el 3 de julio de 2026.", None, "unresolved"),
)
NEW = (
    Notice("blades", BLADES, "La nueva fecha será el 28 de agosto. "
           "El plazo de devolución acaba el 7 de agosto de 2023.", 2023, "new", "2023-08-28"),
    Notice("paseo-bellavista", WALKS, "Aplazado por lluvia el 03/03/18. Nueva fecha 17/03/18.",
           2018, "new", "2018-03-17"),
    Notice("paseo-triana", WALKS, "Aplazado por lluvia el 10/03/18. Nueva fecha 26/05/18.",
           2018, "new", "2018-05-26"),
    Notice("paseo-casco", WALKS, "Tercera jornada: 07/04/18.", 2018, "unresolved"),
    Notice("biblioteca-concierto", BOOK, "El concierto se aplazó por mal tiempo y está a la espera de nueva fecha.",
           2022, "pending"),
    Notice("biblioteca-yincana", BOOK, "La yincana ha sido aplazada al viernes 23 de mayo por la lluvia.",
           2022, "date-conflict"),
    Notice("acta-unicornio", MINUTES, "Posponer el concierto para el día 10 de abril de 2021, antes previsto "
           "para el 5 de junio de 2020, condicionado a que exista crédito suficiente.", None, "unresolved"),
)

WEEK = "lunes martes miércoles jueves viernes sábado domingo".split()
DATE = (r"(?:(?P<num>\d{1,2}/\d{1,2}/(?:\d{4}|\d{2}))|"
        rf"(?:(?P<weekday>{'|'.join(WEEK)}) )?(?P<day>\d{{1,2}}) de "
        rf"(?P<month>{'|'.join(MONTHS)})(?: de (?P<year>\d{{4}}))?)")
DATE = re.compile(r"\b" + DATE + r"\b", re.I)
NEW_CUE = re.compile(r"(?:\bnueva fecha(?:\s*[:=]| será)?|\b(?:ha sido aplazad[oa]|se aplaza) al)"
                     r"(?:\s+el(?: día)?)?\s+$", re.I)
PENDING = re.compile(r"\b(?:comunicaremos la nueva fecha|a la espera de nueva fecha|hasta nueva fecha)\b", re.I)
UNSAFE = re.compile(r"\b(?:si|no|podría|podrá|posible|propuesta|condicionad\w*|tentativ\w*|reembolso|devoluci[oó]n)\b", re.I)


def as_date(m, hint):
    if m["num"]:
        d, mo, y = m["num"].split("/")
        if len(y) == 2:
            if hint is None or hint % 100 != int(y):
                return None
            y = str(hint)
    else:
        d, mo, y = m["day"], MONTHS[m["month"].lower()], m["year"] or hint
    if y is None:
        return None
    try:
        return date(int(y), int(mo), int(d))
    except ValueError:
        return None


def candidates(block, hint, *, weekday_guard=True):
    """Output state, value, and exact evidence span in the supplied block."""
    concrete, pending, bad = {}, None, None
    for clause in re.finditer(r"[^.\n]+", block):
        s = clause[0]
        if UNSAFE.search(s):
            continue
        p = PENDING.search(s)
        if p:
            pending = (clause.start() + p.start(), clause.start() + p.end())
        for m in DATE.finditer(s):
            if not NEW_CUE.search(s[:m.start()]):
                continue
            d = as_date(m, hint)
            if d is None:
                continue
            span = (clause.start() + m.start(), clause.start() + m.end())
            if weekday_guard and m["weekday"] and WEEK[d.weekday()] != m["weekday"].lower():
                bad = span
            else:
                concrete[d.isoformat()] = span
    if bad:
        return "date-conflict", None, bad
    if len(concrete) > 1 or (concrete and pending):
        return "unresolved", None, None
    if concrete:
        value, span = next(iter(concrete.items()))
        return "new", value, span
    return ("pending", None, pending) if pending else ("unresolved", None, None)


def prior(block, hint):
    status, _, value = explicit_forward(block)
    if value:
        m = DATE.fullmatch(value)
        d = as_date(m, hint) if m else None
        if d:
            return "new", d.isoformat(), None
    if status == "pending":
        return "pending", None, None
    return "unresolved", None, None


def last_date(block, hint):
    dates = list(DATE.finditer(block))
    d = as_date(dates[-1], hint) if dates else None
    return ("new", d.isoformat(), None) if d else ("unresolved", None, None)


def evaluate():
    out = {}
    for bank, notices in (("prior_examples", KNOWN), ("additional_examples", NEW)):
        for name, arm in (("last", last_date), ("prior", prior), ("cue", candidates),
                          ("cue_no_weekday", lambda b, h: candidates(b, h, weekday_guard=False))):
            counts, results = Counter(), []
            for n in notices:
                state, value, span = arm(n.block, n.year)
                counts["exact"] += (state, value) == (n.status, n.value)
                counts["unsupported_dates"] += value is not None and value != n.value
                results.append((n.key, state, value, n.block[slice(*span)] if span else None))
            out[bank, name] = (counts, results)
    return out


if __name__ == "__main__":
    for key, result in evaluate().items():
        print(key, result)
