"""Frozen DEV2 probe: date role, not conflict detection or retrieval quality.

Short paraphrases of public organizer notices; the target occurrence and
passage are already selected. Never write these candidates to memory.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import date
import json
import re


@dataclass(frozen=True)
class Case:
    slug: str
    source: str
    passage: str
    expected_status: str
    expected_old: str | None = None
    expected_new: str | None = None


JOMCAL = "https://www.malaga.eu/eventos/jomcal/"
FEMP = ("https://www.femp.es/noticias/2026/05/22/"
        "la-femp-aborda-la-incorporacion-de-los-tributos-locales-a-la-carpeta-ciudadana")
VAL = "https://www.valencia.es/es/-/programa-final-de-la-gran-feria-de-val%C3%A8ncia"
RUI = "https://www.ruidera.es/actualidad/291/importante-aplazado-el-espectaculo-piromusical-del-14-de-agosto"
REC = "https://www.recas.es/noticia/festival-taurino-aplazado"
SAL = "https://www.ayto-salobrena.es/web/2026/10/28/comunicado-oficial-aplazamiento-de-la-programacion-de-halloween/"
MAR = ("https://www.marbella.es/actualidad/noticias/"
       "el-concierto-de-la-filarmonica-de-malaga-se-traslada-al-palacio-de-congresos-por-razones-meteorologicas.html")
CAS = "https://www.lineaverdehuelva.com/lv/comunicaciones.asp?comunicacion=669868&page=4"

CASES = (
    Case("jomcal-rescheduled", JOMCAL,
         "Las XIII JOMCAL, previstas para el 12 y 13 de noviembre de 2026, se aplazan al 4 y 5 de marzo de 2027.",
         "rescheduled", "12 y 13 de noviembre de 2026", "4 y 5 de marzo de 2027"),
    Case("la-pelona-new-before-old-in-prose", VAL,
         "El Parc Central acogerá a La Pelona el 24 de julio de 2025 a las 20:00, tras el aplazamiento del 12 de julio de 2025.",
         "rescheduled", "12 de julio de 2025", "24 de julio de 2025"),
    Case("ruidera-conditional", RUI,
         "El espectáculo previsto para el 14 de agosto queda aplazado. La concejalía estudia otra fecha si las condiciones lo permiten.",
         "pending", "14 de agosto"),
    Case("recas-pending", REC,
         "El festival previsto para el 1 de febrero queda aplazado. La fecha nueva se anunciará al evaluar alternativas.",
         "pending", "1 de febrero"),
    Case("salobrena-cross-month", SAL,
         "Las actividades previstas para el 31 de octubre y 1 de noviembre quedan aplazadas. Las nuevas fechas se comunicarán cuando se concreten.",
         "pending", "31 de octubre y 1 de noviembre"),
    Case("huelva-pending", CAS,
         "El festival previsto para el 3 de diciembre queda aplazado hasta nueva fecha. La fecha se anunciará cuando esté confirmada.",
         "pending", "3 de diciembre"),
    Case("femp-original", FEMP,
         "La decimotercera edición se celebrará el 12 y 13 de noviembre en Málaga.",
         "abstain"),
    Case("valencia-two-sessions-not-an-update", VAL,
         "El Envidioso tendrá una función matinal y otra vespertina el 26 de julio de 2025.",
         "abstain"),
    Case("marbella-only-venue-changed", MAR,
         "El concierto previsto para el 12 de septiembre se traslada al Palacio de Congresos y mantiene el mismo horario.",
         "abstain"),
)

MONTHS = {m: n for n, m in enumerate(
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(), 1
)}
MONTH = "|".join(MONTHS)
D = r"(?:[1-9]|[12][0-9]|3[01])"
FULL = rf"{D} de (?:{MONTH})(?: de [0-9]{{4}})?"
VALUE = rf"(?:{FULL} y {FULL}|(?:{D} y )?{FULL})"
DATES = re.compile(rf"\b{VALUE}\b", re.I)
UPDATE = re.compile(r"\b(?:aplaza\w*|aplazamiento|pospone\w*|pospuesto\w*|traslad[ao]\w*)\b", re.I)
FORWARD = re.compile(
    rf"(?:, )?previst[oa]s? para el (?P<old>{VALUE}),? se aplaz(?:a|an) al (?P<new>{VALUE})[.]",
    re.I,
)
PENDING = re.compile(
    rf"previst[oa]s? para el (?P<old>{VALUE}) qued(?:a|an) aplazad[oa]s?(?: hasta nueva fecha)?[.]",
    re.I,
)


def valid(value):
    """Check individual dates; a yearless date isn't assigned a claimed year."""
    parts = value.casefold().split(" y ")
    for i, part in enumerate(parts):
        if " de " not in part:
            part += " de " + " de ".join(parts[i + 1].split(" de ")[1:])
        day, month, *year = part.split(" de ")
        try:
            date(int(year[0]) if year else 2000, MONTHS[month], int(day))
        except (ValueError, KeyError):
            return False
    return True


def last_mentioned(passage):
    dates = DATES.findall(passage)
    if not dates or not UPDATE.search(passage):
        return "abstain", None, None
    return "rescheduled", dates[0] if len(dates) > 1 else None, dates[-1]


def explicit_forward(passage):
    # Must be an affirmative clause for the already-authorized same occurrence.
    # Counterfactual/modal clauses, public timestamps, context outside the window
    # and edited/stale receipts are upstream concerns, not inferred here.
    sentence = passage.split(". ", 1)[0].removesuffix(".") + "."
    if re.search(r"\b(?:no|si|podría|podrían|probablemente|quizá)\b", sentence, re.I):
        return "abstain", None, None
    paths = ((FORWARD, "rescheduled"), (PENDING, "pending"))
    for pattern, status in paths:
        match = pattern.search(sentence)
        if not match:
            continue
        old, new = match["old"], match.groupdict().get("new")
        if valid(old) and (new is None or valid(new)) and old.casefold() != (new or "").casefold():
            return status, old, new
    return "abstain", None, None


def evaluate():
    out = {}
    for handler in (last_mentioned, explicit_forward):
        counts, rows = Counter(), []
        for c in CASES:
            result = handler(c.passage)
            expected = (c.expected_status, c.expected_old, c.expected_new)
            counts["exact"] += result == expected
            counts["wrong_current_date"] += result[2] is not None and result[2] != expected[2]
            counts["missed_reschedule"] += c.expected_status == "rescheduled" and result != expected
            counts["pending_correct"] += c.expected_status == "pending" and result == expected
            counts["abstained_control"] += c.expected_status == "abstain" and result == expected
            rows.append(dict(case=c.slug, source=c.source, expected=expected, got=result))
        out[handler.__name__] = dict(counts=counts, rows=rows)
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
