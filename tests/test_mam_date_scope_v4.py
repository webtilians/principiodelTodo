"""MAM DEV: event-scoped revocations over fixed top-2 hybrid retrieval.

Six synthetic contrast pairs from the prior decision-only diagnostic. Run with
PYTHONPATH=src python -m tests.test_mam_date_scope_v4. Not confirmatory data.
"""
import json
import re
from datetime import datetime

from tests.test_mam_date_context_v3 import (
    DECISION, DESTINATION, FORWARD, VETO, HashEmbeddingProvider, MemoryKind,
    MemoryRecord, SQLiteCognitiveMemoryStore, extract, normalize,
)

QUERY = "fecha proyecto Prisma demo"
START = "Para la demo, se confirma del martes al jueves. La visita pasa al viernes."
REVERSED = "La visita pasa al viernes. Para la demo, se confirma del martes al jueves."
SUFFIXES = (
    "Anotación sobre la {arg}. Borrad esa anotación y venid el día de siempre",
    "Sobre el cambio de la {arg}. El cambio solo se anotó para un simulacro de evacuación",
    "Sobre el cambio de la {arg}. Se revoca ese cambio por falta de sala",
    "Quitad del calendario el cambio al {arg} y avisad a los asistentes de que vengan el día de siempre",
    "El aviso al pie responde al {arg} de los dos cambios. Borrad esa anotación y venid el día de siempre",
    "El aviso al pie responde al {arg} de los dos cambios. Se revoca ese cambio por falta de sala",
)
ARGS = (("demo", "visita"),) * 3 + (("jueves", "viernes"), ("primero", "segundo"), ("segundo", "primero"))
EVENT = re.compile(r"\b(demo|visita)\b")
INDIRECT = re.compile(r"\b(?:borrad esa anotacion|quitad del calendario)\b")
DAY_TARGET = re.compile(r"\bcambio al (lunes|martes|miercoles|jueves|viernes|sabado|domingo)\b")


def cases():
    for i, (suffix, pair) in enumerate(zip(SUFFIXES, ARGS), start=1):
        for valid, arg in enumerate(pair):
            yield i, bool(valid), (REVERSED if i == 6 else START) + " " + suffix.format(arg=arg) + "."


def scoped(text, *, fallback_recent=False):
    """Return a date pair and a decision; never force an ambiguous reference."""
    events = []
    cited = set()
    for sentence in re.split(r"[.!?;]+", normalize(text)):
        names = {m.group(1) for m in EVENT.finditer(sentence)}
        forward = FORWARD.search(sentence)
        destination = DESTINATION.search(sentence)
        if DECISION.search(sentence) and len(names) == 1 and (forward or destination):
            events.append((next(iter(names)), forward.groups() if forward else (None, destination.group(1))))
            cited = set()
            continue
        if not (VETO.search(sentence) or INDIRECT.search(sentence)):
            if names:
                cited = names
            elif sentence.strip():
                cited = set()
            continue
        target_day = DAY_TARGET.search(sentence)
        target = names
        if not target and target_day:
            target = {name for name, pair in events if pair[1] == target_day.group(1)}
        if not target:
            target = cited
        if not target and fallback_recent and events:
            target = {events[-1][0]}
        if len(target) != 1:
            return None, "ambiguous"
        if "demo" in target:
            return None, "revoked"
    choices = {pair for name, pair in events if name == "demo" and pair[0] and pair[0] != pair[1]}
    return (next(iter(choices)), "supported") if len(choices) == 1 else (None, "ambiguous")


def hybrid(caption, scenario):
    old = "Fecha proyecto Prisma demo: ficha canónica."
    ref = "Fecha proyecto Prisma demo: acta de referencia."
    if scenario == "evidence_already_indexed":
        ref = "Minuta de operaciones semanales."
        caption = "Fecha proyecto Prisma demo: " + caption
    with_store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    try:
        for key, content in (("a", old), ("b", ref), ("c", caption)):
            now = datetime(2026, 12, 1)
            with_store.add(MemoryRecord(content, MemoryKind.EPISODIC, 0.5, id=key,
                                        created_at=now, updated_at=now), alone=True)
        return tuple(r.id for r in with_store.search(QUERY, top_k=2, record_access=False))
    finally:
        with_store.close()


ARMS = ("hybrid", "whole_citation", "global_extended", "scoped", "scoped_force_recent")
SCENARIOS = ("same_as_v3", "evidence_already_indexed")


def run():
    report = {}
    for scenario in SCENARIOS:
        rows = []
        for i, valid, caption in cases():
            base = hybrid(caption, scenario)
            gold = ("martes", "jueves") if valid else None
            expected = {"a", "c" if valid else "b"}
            whole = extract(caption, True)
            ext = whole if not INDIRECT.search(normalize(caption)) else None
            scope, decision = scoped(caption)
            force, forced_decision = scoped(caption, fallback_recent=True)
            proposals = [None, whole, ext, scope, force]
            ranks = [tuple(dict.fromkeys((base[0], "c", *base)))[:2] if pair else base for pair in proposals]
            hits = [expected <= set(rank) and (not pair or pair == gold) for rank, pair in zip(ranks, proposals)]
            rows.append({"pair": i, "valid": valid, "base": base, "ranks": ranks, "hits": hits,
                         "proposals": proposals, "decision": decision, "forced_decision": forced_decision})
        report[scenario] = {"arms": {
            name: {"hits": sum(row["hits"][k] for row in rows),
                   "gains": sum(not row["hits"][0] and row["hits"][k] for row in rows),
                   "losses": sum(row["hits"][0] and not row["hits"][k] for row in rows),
                   "false_promotions": sum(not row["valid"] and row["proposals"][k] is not None for row in rows)}
            for k, name in enumerate(ARMS)}, "rows": rows}
    return report


def test_scope_contract_and_fixed_budget():
    for result in run().values():
        assert len(result["rows"]) == 12
        for row in result["rows"]:
            assert len(row["base"]) == 2
            assert all(len(rank) == 2 for rank in row["ranks"])
            if row["decision"] == "ambiguous":
                assert row["ranks"][3] == row["base"]
                assert row["proposals"][3] is None
            if row["pair"] <= 4:
                assert row["decision"] == ("supported" if row["valid"] else "revoked")
            else:
                assert row["decision"] == "ambiguous"
        assert result["arms"]["scoped"]["false_promotions"] == 0


if __name__ == "__main__":
    test_scope_contract_and_fixed_budget()
    print(json.dumps({key: value["arms"] for key, value in run().items()}, ensure_ascii=False))
