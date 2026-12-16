"""Public-source development probe, frozen separately from detector changes.

Short paraphrases traceable to city/organizer notices, not an independent held-out
test set for any later tuning. For actual updates the old and new values were
not simultaneously valid. Counterfactual overlap tests value comparability;
the non-overlap replay tests that an ordinary schedule change is not an alarm.
No external calls or production data.
"""
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_es_pair_conflicts import Context, Receipt, _parse, detect_pair


@dataclass(frozen=True)
class Case:
    slug: str
    url: str
    field: str
    old: str
    new: str
    update: bool


ALH = "https://alhaurindelatorre.es/agenda/navidad-2024-25-gran-cabalgata-de-los-reyes-magos-de-oriente/"
VAL = "https://www.valencia.es/es/-/cambio-fecha-concierto-pablo-verdeguer-fira-val%C3%A8ncia"
TOR = "https://www.ayto-torrejon.es/app/noticia?nid=28273"
MAN = "https://www.manzanares.es/actualidad/noticias/fiestas-patronales-manzanares-pendientes-tiempo"
MON = "https://www.bandomovil.com/montemayordelrio"
TOL = "https://www.toledo.es/category/prensa/prensa-festejos/page/37/"
VLL = "https://www.valladolid.es/en/ayuntamiento/notas-prensa/40-personajes-infantiles-acompanaran-ocho-carrozas-cabalgat"

CASES = (
    Case("alhaurin-outset", ALH, "hour",
         "La cabalgata de Alhaurín de la Torre sale a las 17:00.",
         "La cabalgata de Alhaurín de la Torre saldrá a las 11:00.", True),
    Case("montemayor-start", MON, "hour",
         "El cartel anuncia al grupo Timanfaya a las 00:00.",
         "La actuación del grupo Timanfaya será a las 18:30.", True),
    Case("toledo-start", TOL, "hour",
         "Marlango tocará a las 22:00 en Toledo.",
         "El concierto de Marlango en Toledo empieza a las 23:00.", True),
    Case("manzanares-venue", MAN, "location",
         "El concierto de la banda tendrá lugar en la lonja de la plaza de San Francisco.",
         "La banda dará el concierto en el Gran Teatro.", True),
    Case("valencia-date", VAL, "date",
         "La actuación de Pablo Verdeguer es el 10 de julio.",
         "Pablo Verdeguer actúa el 9 de julio.", True),
    Case("torrejon-date", TOR, "date",
         "Palabra de Reina se representa el 29 de noviembre.",
         "La nueva función de Palabra de Reina será el 18 de diciembre.", True),
    Case("alhaurin-traffic-v-parade", ALH, "hour",
         "El corte de tráfico empieza a las 08:00.",
         "La cabalgata sale a las 11:00.", False),
    Case("manzanares-hour-unchanged", MAN, "hour",
         "El concierto de la banda empieza a las diez de la noche.",
         "El concierto de la banda será a las 22:00.", False),
    Case("valladolid-annual-scope", VLL, "hour",
         "En años anteriores la cabalgata arrancaba a las 19:30.",
         "La cabalgata de 2016 arranca a las 18:30.", False),
    Case("torrejon-refund-start-v-end", TOR, "hour",
         "Los sábados la taquilla abre a las 12:00 para efectuar devoluciones.",
         "Los sábados termina a las 14:00 el plazo diario de devolución en taquilla.", False),
    Case("valencia-day-v-hour", VAL, "hour",
         "El concierto de Pablo Verdeguer es el jueves 9 de julio.",
         "El concierto empieza a las 20:30.", False),
    Case("alhaurin-cancellation-v-parade-event", ALH, "hour",
         "Se cancela la función de Alicia en el País de las Maravillas.",
         "La cabalgata sí saldrá a las 11:00.", False),
)

SCOPE = ("public-agenda-dev", "manual-pair", "not-production")
MOMENT = datetime(2026, 12, 16, tzinfo=timezone.utc)


def evaluate(cases=CASES):
    results, counters = [], Counter()
    for case in cases:
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        try:
            contexts, receipts = {}, {}
            recognized = 0
            for rid, text in (("a", case.old), ("b", case.new)):
                db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, content=text, importance=0.5,
                                    created_at=MOMENT), alone=True)
                contexts[rid] = Context(SCOPE, case.slug, case.field, MOMENT, MOMENT + timedelta(days=1),
                                        True, True)
                receipts[rid] = Receipt(SCOPE, rid, sha256(text.encode()).hexdigest(), MOMENT)
                recognized += _parse(rid, text) is not None

            def check(ctx):
                got = detect_pair(db, SCOPE, ("a", "b"), ctx, as_of=MOMENT, known_at=MOMENT, receipts=receipts)
                if got:
                    assert tuple(c.memory_id for c in got.citations) == ("a", "b")
                return bool(got)

            # Optimistic oracle for same-event overlap; some negatives intentionally retain
            # that oracle to see if different attributes are conflated given a bad link.
            conflict = check(contexts)
            counters["hits" if case.update and conflict else
                     "misses" if case.update else "false_alarms" if conflict else "correct_abstentions"] += 1
            if case.update:
                separated = {**contexts, "b": replace(contexts["b"], start=MOMENT + timedelta(hours=1))}
                counters["false_alerts_nonoverlap"] += check(separated)
            results.append({"case": case.slug, "field": case.field, "url": case.url,
                            "value_changes": case.update, "recognized": recognized, "conflict": conflict})
        finally:
            db.close()
    fields = ("hits", "misses", "false_alarms", "correct_abstentions", "false_alerts_nonoverlap")
    return {"counts": {field: counters[field] for field in fields}, "cases": results}


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
