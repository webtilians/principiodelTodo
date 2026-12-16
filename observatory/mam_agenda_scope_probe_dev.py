"""One-passage budget for multi-event municipal sources.

Paraphrased records: event labels correspond to names or row labels in the
public documents. Same source passages and parser for each arm.
"""
from collections import Counter
from datetime import datetime
import json
import re
import unicodedata

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_es_agenda_notice_roles_dev import BOOK, WALKS, candidates

ROWS = (
    ("bellavista", WALKS, 2018, "Primera jornada Bellavista-La Palmera",
     "Aplazado por lluvia el 03/03/18. Nueva fecha 17/03/18."),
    ("triana", WALKS, 2018, "Segunda jornada Triana-Los Remedios",
     "Aplazado por lluvia el 10/03/18. Nueva fecha 26/05/18."),
    ("casco", WALKS, 2018, "Tercera jornada Casco Antiguo", "Fecha del paseo: 07/04/18."),
    ("bellavista-2", WALKS, 2018, "Undécima jornada Bellavista-La Palmera", "Fecha del paseo: 06/10/18."),
    ("triana-2", WALKS, 2018, "Duodécima jornada Triana-Los Remedios", "Fecha del paseo: 20/10/18."),
    ("yincana", BOOK, 2022, "Un tesoro por descubrir",
     "La yincana de Las Columnas ha sido aplazada al viernes 23 de mayo por la lluvia."),
    ("concert", BOOK, 2022, "Ensemble de trompas",
     "El concierto de la Biblioteca Felipe González se aplazó por mal tiempo y está a la espera de nueva fecha."),
    ("story", BOOK, 2022, "Contar con A de andaluz", "Actividad infantil del 20 de abril a las 10:00 y 11:30."),
    ("swap", BOOK, 2022, "Bibliotrueque", "Intercambio de libros y películas del 20 de abril a las 16:00."),
)
QUERIES = (
    (WALKS, "¿Nueva fecha de la primera jornada Bellavista La Palmera?", "bellavista"),
    (WALKS, "¿Qué pasó con la segunda jornada Triana Los Remedios?", "triana"),
    (WALKS, "¿Cambió la tercera jornada Casco Antiguo?", "casco"),
    (WALKS, "¿Cambió la undécima jornada Bellavista La Palmera?", "bellavista-2"),
    (WALKS, "¿Cambió la duodécima jornada Triana Los Remedios?", "triana-2"),
    (WALKS, "¿Nueva fecha de Bellavista La Palmera?", None),
    (WALKS, "¿Nueva fecha de Triana Los Remedios?", None),
    (BOOK, "¿Cuándo quedó Un tesoro por descubrir?", "yincana"),
    (BOOK, "¿Hay fecha para el Ensemble de trompas tras el aplazamiento?", "concert"),
    (BOOK, "¿Cambió Contar con A de andaluz?", "story"),
    (BOOK, "¿Cambió la fecha de Bibliotrueque?", "swap"),
    (BOOK, "¿Qué fecha se aplazó en la Biblioteca Felipe González?", None),
)
GOLD = {"bellavista": ("new", "2018-03-17"), "triana": ("new", "2018-05-26"),
        "yincana": ("date-conflict", None), "concert": ("pending", None)}
CAP = 260


def words(s):
    folded = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.findall(r"\w+", folded)


def match_label(question, choices):
    """Match a unique complete label; do not infer missing qualifiers."""
    seq = words(question)
    exact = [r for r in choices if " " + " ".join(words(r[3])) + " " in " " + " ".join(seq) + " "]
    return exact[0] if len(exact) == 1 else None


def evaluate():
    out = {}
    for url in (WALKS, BOOK):
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        choices = [r for r in ROWS if r[1] == url]
        try:
            byid = {r[0]: r for r in choices}
            for rid, _, _, label, block in choices:
                db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, importance=.5,
                                    content=f"{label}. {block}", created_at=datetime(2026, 12, 16)), alone=True)
            for _, question, gold in (q for q in QUERIES if q[0] == url):
                ranked = db.search(question, top_k=1, record_access=False)
                arms = (("hybrid", byid[ranked[0].id] if ranked else None),
                        ("label", match_label(question, choices)))
                for name, row in arms:
                    payload = (f"[{row[0]}] {row[3]}. {row[4]}") if row else ""
                    got = row[0] if row and len(payload.encode("utf-8")) <= CAP else None
                    status = candidates(row[4], row[2])[:2] if got else ("unresolved", None)
                    target = GOLD.get(gold, ("unresolved", None))
                    counts, rows = out.setdefault(name, (Counter(), []))
                    counts["exact_row"] += got == gold
                    counts["exact_both"] += got == gold and target == status
                    counts["wrong_scope"] += got is not None and got != gold
                    counts["wrong_scope_signal"] += got is not None and got != gold and status[0] != "unresolved"
                    rows.append((question, gold, got, status))
        finally:
            db.close()
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))
