"""Development comparison: an ordinal is local to a confirmed city and edition."""
from collections import Counter
import re

from observatory.mam_agenda_ordinal_scope_dev import POS, QUERIES, ROWS, WALKS, select, words

SCOPE = ("sevilla", 2018)
ROWS_LOCAL = tuple(row for row in ROWS if row[1] == WALKS)
# Tail is deliberately bounded. No locality denylist or guessing from an unknown name.
CONNECTOR = re.compile(r"^(?:(?:el )?de |por |en )")
LEAD = re.compile(
    r"(?:(?:a que fecha paso|tienes el nuevo dia|se movio|se aplazo|hay cambio para|nueva fecha|hay nueva fecha para)(?: el| del| la| de la)?)?"
)
EXTENDED = (
    ("Sevilla 2018: ¿Se aplazó el paseo 11?", "bellavista-2"),
    ("Málaga 2018: ¿Se aplazó el paseo 11?", None),
    ("Sevilla 2025: ¿Se aplazó el paseo 11?", None),
    ("¿Nueva fecha del primer paseo de Almensilla?", None),
    ("¿Nueva fecha del primer paseo de Bellavista, Málaga?", None),
    ("¿Se aplazó el primer paseo de Bellavista o de Málaga?", None),
    ("¿Hay nueva fecha para el paseo 11 de Sevilla?", "bellavista-2"),
    ("¿Se aplazó el paseo 11 al final?", "bellavista-2"),
    ("¿En Córdoba se aplazó el paseo 11?", None),
    ("En Almensilla, ¿se aplazó el paseo 11?", None),
)


def gated(question, rows, *, confirmed=None):
    prefix, separator, remainder = question.partition(":")
    if separator:
        parts = words(prefix)
        if tuple(parts) != (SCOPE[0], str(SCOPE[1])):
            return None
        scope, question = SCOPE, remainder
    else:
        scope = confirmed
    s = " ".join(words(question))
    matches = tuple(POS.finditer(s))
    if len(matches) != 1:
        return None
    if not LEAD.fullmatch(s[:matches[0].start()].strip()):
        return None
    tail = s[matches[0].end():].strip()
    if tail == "al final":
        tail = ""
    if tail.endswith(" en 2018"):
        tail = tail[:-len(" en 2018")]
    tail = CONNECTOR.sub("", tail)

    if tail == SCOPE[0]:
        tail = ""
    if scope != SCOPE:
        return None
    found = select(question, rows, edition=SCOPE[1])
    if not found:
        return None
    full = found[3].split(maxsplit=2)[2]
    district = {" ".join(words(name)) for name in (full, *full.split("-"))}
    # Match the entire place phrase, using only sublabels delimited by the source.
    if tail and tail not in district:
        return None
    return found


def evaluate_gated(cases, *, confirmed):
    result = Counter(correct=0, abstained=0, wrong=0, missed=0)
    for question, expected in cases:
        found = gated(question, ROWS_LOCAL, confirmed=confirmed)
        actual = found[0] if found else None
        if actual == expected:
            result["correct" if expected else "abstained"] += 1
        else:
            result["wrong" if actual else "missed"] += 1
    return dict(result)


def summary():
    return {
        "original_confirmed": evaluate_gated(QUERIES, confirmed=SCOPE),
        "original_unconfirmed": evaluate_gated(QUERIES, confirmed=None),
        "extended_confirmed": evaluate_gated(EXTENDED, confirmed=SCOPE),
        "extended_unconfirmed": evaluate_gated(EXTENDED, confirmed=None),
    }


if __name__ == "__main__":
    print(summary())
