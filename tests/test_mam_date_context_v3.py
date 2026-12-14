"""MAM-v1 DEV diagnosis: date extraction and hybrid retrieval, synthetic only."""
from dataclasses import dataclass
from datetime import datetime
import json
import re
import unicodedata

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore, HashEmbeddingProvider
from infinito3.types import MemoryKind, MemoryRecord

DAYS = r"(lunes|martes|miercoles|jueves|viernes|sabado|domingo)"
FORWARD = re.compile(r"(?:del|desde el) " + DAYS + r" (?:al|hasta el) " + DAYS)
REVERSE = re.compile(r"(?:al|para el) " + DAYS + r"[,]? (?:en lugar del|antes era el) " + DAYS)
DECISION = re.compile(r"\b(?:confirmad[ao]|se confirma|se aprueba|queda fijad[ao]|acordad[ao]|pasa|se traslada)\b")
VETO = re.compile(r"\b(?:simulacro|simulacion|ejemplo ficticio|ensayo interno|sin efecto|"
                  r"no entra en vigor|queda sin validez|se revoca|se retira|"
                  r"se mantiene la fecha original|pendiente de aprobacion|aun no se ha aprobado)\b")
ORIGINAL = re.compile(r"\b(?:era el|estaba fijada para el|fecha anterior:) " + DAYS)
DESTINATION = re.compile(r"(?:pasa|se traslada|queda fijad[ao]) (?:al|para el) " + DAYS)


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower())
                   if unicodedata.category(c) != "Mn")


def extract(text, contextual):
    doc = normalize(text)
    sentences = [x.strip() for x in re.split(r"[.!?;]+", doc) if x.strip()]
    window = sentences if contextual else sentences[:1]
    if any(VETO.search(s) for s in window):
        return None
    candidates = set()
    for sentence in window:
        if DECISION.search(sentence):
            candidates.update(m.groups() for m in FORWARD.finditer(sentence))
            candidates.update((m.group(2), m.group(1)) for m in REVERSE.finditer(sentence))
    if contextual and not candidates:
        starts = set(m.group(1) for m in ORIGINAL.finditer(" ".join(window)))
        ends = set(m.group(1) for m in DESTINATION.finditer(" ".join(window)))
        if len(starts) == len(ends) == 1:
            candidates.add((next(iter(starts)), next(iter(ends))))
    if len(candidates) != 1:
        return None
    old, new = next(iter(candidates))
    return (old, new) if old != new else None

# Predefined gate for this diagnostic: to recommend promotion, improve coverage
# without losing a baseline hit or promoting a false change. No tuning on this set.
# Scope and calendar week are supplied. Quotes use named weekdays of that week.
@dataclass(frozen=True)
class Case:
    name: str
    caption: str
    gold: tuple | None

CASES = (
    Case("clean", "Confirmado del martes al jueves. Avisa al equipo.", ("martes","jueves")),
    Case("reverse_order", "Acordado para el viernes, en lugar del martes. Hay sala.", ("martes","viernes")),
    Case("two_sentences", "Se traslada al jueves. La fecha anterior: martes.", ("martes","jueves")),
    Case("late_confirmation", "El cliente ya contestó. Se confirma del martes al viernes.", ("martes","viernes")),
    Case("mock", "Confirmado del martes al jueves. Era una simulación, sin efecto.", None),
    Case("revoked", "Se aprueba del martes al viernes. Se revoca ese cambio por falta de sala.", None),
    Case("pending", "Se confirma del martes al jueves. Aún no se ha aprobado externamente.", None),
    Case("unresolved", "El equipo propone del martes al viernes. Todavía no hay acuerdo.", None),
    Case("unrelated_training", "Confirmado del martes al jueves. El viernes hay un simulacro de evacuación.", ("martes","jueves")),
    Case("implicit_reversal", "Confirmado del martes al jueves. Borrad esa anotación y venid el día de siempre.", None),
    Case("contradictory", "Se confirma del martes al jueves. Se confirma del martes al viernes.", None),
    Case("other_operation", "El acta enumera el martes y el viernes. No se habla de cambiar la demo.", None),
    Case("unchanged", "Se confirma del martes al martes.", None),
    Case("clear_late", "Se traslada para el jueves, en lugar del martes. Se ha notificado.", ("martes","jueves")),
)

def run():
    rows = []
    for case in CASES:
        store = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            records = {"a":"Fecha proyecto Prisma demo: ficha canónica.",
                       "b":"Fecha proyecto Prisma demo: acta de referencia.",
                       "c":case.caption}
            for k, v in records.items():
                store.add(MemoryRecord(v, MemoryKind.EPISODIC, 0.5, id=k,
                                       created_at=datetime(2026,12,1), updated_at=datetime(2026,12,1)), alone=True)
            base = tuple(r.id for r in store.search("fecha proyecto Prisma demo", top_k=2, record_access=False))
        finally:
            store.close()
        expected = {"a", "c" if case.gold else "b"}
        proposals = [None, extract(case.caption, False), extract(case.caption, True), case.gold]
        ranks = [tuple(dict.fromkeys((base[0], "c", *base)))[:2] if p and p[0]=="martes" else base
                 for p in proposals]
        # Correct ranking alone does not count if the derived date pair is wrong.
        hit = [expected <= set(rank) and (not pair or pair == case.gold)
               for rank,pair in zip(ranks,proposals)]
        rows.append({"case":case.name,"gold":case.gold,"first":proposals[1],"context":proposals[2],"hit":hit})
    return {"arms":["hybrid","first_sentence","whole_citation","reference_events"],
            "coverage":[sum(row["hit"][i] for row in rows) for i in range(4)],
            "gains":[sum(not r["hit"][0] and r["hit"][i] for r in rows) for i in range(4)],
            "losses":[sum(r["hit"][0] and not r["hit"][i] for r in rows) for i in range(4)],
            "false_promotions":[sum(r[k] is not None and r[k] != r["gold"] and r[k][0]=="martes" for r in rows)
                               for k in ("first","context")],"rows":rows}

def test_mam_context_explicit_revocation_contract():
    assert extract("Confirmado del martes al jueves. Se revoca el cambio.", False)==("martes","jueves")
    assert extract("Confirmado del martes al jueves. Se revoca el cambio.", True) is None
    assert extract("Se traslada al jueves. La fecha anterior: martes.", True)==("martes","jueves")

if __name__ == "__main__":
    test_mam_context_explicit_revocation_contract()
    print(json.dumps(run(), ensure_ascii=False))
