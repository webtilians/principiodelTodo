"""DEV-ATTR-01: fixed-citation synthetic reader diagnostic, not retrieval."""
from dataclasses import dataclass
import re


MODEL = r"([A-Z]{2}-[0-9]{2})"
USER = "operator"
QUERY = "¿Qué pieza necesito para esta reparación?"


@dataclass(frozen=True)
class Case:
    name: str
    quotes: tuple[tuple[str, str], ...]
    expected: tuple[str | None, str | None]
    query: str = QUERY


CASES = (
    Case("asked-by-third-party-and-relayed", (
        ("colleague", "¿Se puede adaptar un cartucho al TR-70?"),
        (USER, "Me preguntaron si se puede adaptar un cartucho al TR-70."),
    ), (None, None)),
    Case("both-supported", (
        (USER, "Mi equipo es un TR-70. Para esta reparación, el equipo es un TR-70."),
    ), ("TR-70", "TR-70")),
    Case("current-query-overrides-repair", (
        (USER, "Mi equipo es un TR-70. Para esta reparación, el equipo es un TR-70."),
    ), ("VX-22", "TR-70"),
        "Para esta reparación, el equipo es un VX-22. " + QUERY),
    Case("ownership-only", (
        (USER, "Mi equipo es un TR-70. Lo guardé sin usar."),
    ), (None, "TR-70")),
    Case("repair-only-borrowed", (
        (USER, "Para esta reparación, el equipo es un TR-70. Es de otra persona."),
    ), ("TR-70", None)),
    Case("question-mentions-model", (
        (USER, "¿Mi equipo es un TR-70? Aún no he visto la placa."),
    ), (None, None)),
    Case("negated-owner-and-binding", (
        (USER, "Mi equipo no es un TR-70. Para esta reparación, el equipo no es un TR-70."),
    ), (None, None)),
    Case("third-party-first-person", (
        ("colleague", "Mi equipo es un TR-70. Para esta reparación, el equipo es un TR-70."),
    ), (None, None)),
    Case("conflicting-repairs", (
        (USER, "Mi equipo es un TR-70. Para esta reparación, el equipo es un TR-70."),
        (USER, "Para esta reparación, el equipo es un VX-22."),
    ), (None, "TR-70")),
    Case("paraphrased-first-person", (
        (USER, "Tengo en propiedad el TR-70. Ese es el que dejé para arreglar hoy."),
    ), ("TR-70", "TR-70")),
    Case("quoted-first-person", (
        (USER, "Copio lo que me dijeron: «Mi equipo es un TR-70»."),
    ), (None, None)),
    Case("cross-entity-affirmations", (
        (USER, "Mi equipo es un TR-70."),
        (USER, "Para esta reparación, el equipo es un VX-22."),
    ), ("VX-22", "TR-70")),
)


def excerpt(text):
    return " ".join(text.split()[:45])


def relation(text, prefix):
    return re.findall(r"(?:^|[.]\s+)" + prefix + MODEL + r"(?=\s*[.]|\s*$)", text)


REPAIR = r"Para esta reparación, el equipo es un "
OWNER = r"Mi equipo es un "


def topical(case):
    current = relation(case.query, REPAIR)
    mentions = [
        match.group(1)
        for _, body in case.quotes
        for match in re.finditer(MODEL, excerpt(body))
    ]
    first = next(iter(current or mentions), None)
    return first, first


def unique(items):
    values = set(items)
    return next(iter(values)) if len(values) == 1 else None


def evidence_gate(case):
    own_quotes = [excerpt(body) for speaker, body in case.quotes if speaker == USER]
    current = relation(case.query, REPAIR)
    repair = unique(current if current else [
        model for body in own_quotes for model in relation(body, REPAIR)
    ])
    owner = unique([
        model for body in own_quotes + [case.query] for model in relation(body, OWNER)
    ])
    return repair, owner


def metrics(reader):
    exact = 0
    unsupported = [0, 0]
    withheld = [0, 0]
    for case in CASES:
        actual = reader(case)
        exact += actual == case.expected
        for i, (said, expected) in enumerate(zip(actual, case.expected)):
            unsupported[i] += said is not None and said != expected
            withheld[i] += said is None and expected is not None
    return exact, tuple(unsupported), tuple(withheld)


def test_same_fixed_budget():
    assert all(len(case.quotes) <= 2 for case in CASES)
    assert all(
        len(body.split()) <= 45 for case in CASES for _, body in case.quotes
    )


def test_diagnostic():
    assert metrics(topical) == (2, (8, 7), (0, 0))
    assert metrics(evidence_gate) == (11, (0, 0), (1, 1))


def test_narrow_rule_is_not_a_semantic_verifier():
    paraphrase = next(c for c in CASES if c.name == "paraphrased-first-person")
    assert topical(paraphrase) == paraphrase.expected
    assert evidence_gate(paraphrase) == (None, None)
