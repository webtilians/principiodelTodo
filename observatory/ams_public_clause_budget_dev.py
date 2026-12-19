"""Equal-budget DEV probe for response packing, not retention or model answers.

One shared hybrid parent retrieval (SQLite/HashEmbedding), then three local
packers. Only public, paraphrased documentation; no photos or user data.
"""
from collections import Counter
from datetime import datetime
import json
import re
import unicodedata

from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord

STRAVA = "https://developers.strava.com/docs/reference/#api-models-DetailedActivity"
CHANGE = "https://developers.strava.com/docs/changelog/"
APPLE = "https://support.apple.com/guide/iphone/see-photo-and-video-information-iph0edb9c18f/ios"
LOC = "https://support.apple.com/guide/personal-safety/manage-location-metadata-in-photos-ips0d7a5df82/web"
BUDGETS = (125, 225, 390)
LIMITS = (3, 4)

DOCS = {
    "activity": (STRAVA, (
        ("elapsed", "Strava distingue segundos de tiempo transcurrido, elapsed_time, y segundos en movimiento, moving_time."),
        ("start", "El campo start_date identifica el inicio de la actividad y start_date_local su hora local."),
        ("zone", "El campo timezone identifica el huso horario de la actividad."),
        ("media", "El total de fotos y vídeos asociados se informa en total_photo_count."),
    )),
    "privacy": (CHANGE, (
        ("condition", "Strava puede ocultar la hora de inicio de una actividad por privacidad."),
        ("sentinel", "En ese caso, start_date y start_date_local devuelven medianoche más un segundo, no la hora exacta."),
        ("sport", "El API expone el tipo deportivo de la actividad en sport_type."),
    )),
    "photos": (APPLE, (
        ("view", "Fotos del iPhone muestra la fecha, la hora, el archivo y los ajustes de la cámara."),
        ("edit", "En Fotos se pueden editar la fecha, la hora o el lugar de una imagen o un vídeo."),
        ("revert", "Para deshacer ese ajuste de fecha, hora o lugar, abre el ajuste y selecciona Revertir."),
        ("batch", "La edición de la fecha o ubicación se puede aplicar también a varias fotos seleccionadas."),
    )),
    "location": (LOC, (
        ("gps", "Las coordenadas de ubicación pueden quedar integradas en la foto o el vídeo."),
        ("remove", "En Fotos del iPhone, Ajustar ubicación permite quitarla mediante Sin ubicación."),
    )),
}
QUERIES = (
    ("window", "Strava hora inicio y segundos de tiempo transcurrido frente a movimiento", {"elapsed", "start"}),
    ("masked", "Strava qué devuelve start_date_local si oculta la hora por privacidad medianoche", {"condition", "sentinel"}),
    ("cross", "hora de inicio de Strava oculta medianoche y editar fecha de una imagen en Fotos", {"condition", "sentinel", "edit"}),
    ("undo", "en Fotos del iPhone cómo deshacer el ajuste de fecha de una foto y recuperar original", {"edit", "revert"}),
    ("gps", "quitar coordenadas de ubicación integradas en foto del iPhone", {"gps", "remove"}),
    ("media", "Strava total de fotos y vídeos asociados a actividad y su huso horario", {"media", "zone"}),
    ("batch", "puedo editar fecha de varias fotos seleccionadas y cómo deshacer ese ajuste", {"edit", "batch", "revert"}),
)
ARMS = ("whole", "prefix", "clauses", "guarded")
ANAPHOR = ("en ese caso", "ese ajuste", "esa fecha", "dicho cambio", "dicha condición")


def tokens(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return set(re.findall(r"\b\w{3,}\b", s)) - {"para", "que", "una", "del", "las", "los", "qué", "cómo"}


def pack(query, ranked, arm, budget):
    q = tokens(query)
    if arm == "prefix":
        selected, packet = set(), ""
        for rid in ranked:
            block = f"[{rid}] "
            for i, (_, body) in enumerate(DOCS[rid][1]):
                candidate = packet + block + body + "\n"
                if len(candidate.encode("utf-8")) > budget:
                    break
                block += body + " "
                selected.add((rid, i))
            if any(key[0] == rid for key in selected):
                packet += block.rstrip() + "\n"
        return selected, len(packet.encode("utf-8"))
    if arm == "whole":
        options = [tuple((rid, n) for n in range(len(DOCS[rid][1]))) for rid in ranked]
    else:
        scored = []
        for rank, rid in enumerate(ranked):
            for n, (_, body) in enumerate(DOCS[rid][1]):
                hit = len(q & tokens(body))
                if hit:
                    group = ((rid, n),)
                    if arm == "guarded" and n and any(cue in body.lower() for cue in ANAPHOR):
                        group = ((rid, n - 1), *group)
                    scored.append((-hit, rank, n, group))
        options = [row[-1] for row in sorted(scored)]
    selected, packet = set(), ""
    for option in options:
        missing = [key for key in option if key not in selected]
        if arm == "whole":
            # One source identifier for a full block, not one per clause.
            if not missing:
                continue
            rid = missing[0][0]
            line = f"[{rid}] " + " ".join(DOCS[rid][1][n][1] for _, n in missing) + "\n"
        else:
            line = "".join(f"[{rid}:{n + 1}] {DOCS[rid][1][n][1]}\n" for rid, n in missing)
        if len((packet + line).encode("utf-8")) <= budget:
            packet += line
            selected.update(missing)
    return selected, len(packet.encode("utf-8"))


def evidence(selected):
    return {DOCS[rid][1][n][0] for rid, n in selected}


def evaluate():
    records = [MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, importance=.5,
                            content=" ".join(x[1] for x in entries), created_at=datetime(2026, 12, 16),
                            metadata={"source": url}) for rid, (url, entries) in DOCS.items()]
    db = ranking_store(records)
    try:
        for query_id, query, expected in QUERIES:
            for limit in LIMITS:
                ranked = [r.id for r in db.search(query, top_k=limit, record_access=False)]
                for arm in ARMS:
                    for budget in BUDGETS:
                        chosen, size = pack(query, ranked, arm, budget)
                        found = evidence(chosen)
                        yield dict(query=query_id, arm=arm, budget=budget, limit=limit, used=size, ranked=ranked,
                                   kept=len(found & expected), total=len(expected), complete=int(expected <= found),
                                   absent=len(expected - evidence({(rid, n) for rid in ranked
                                                                   for n in range(len(DOCS[rid][1]))})),
                                   irrelevant=len(found - expected),
                                   orphaned=sum(x in found and y not in found for x, y in (("sentinel", "condition"),
                                                                                          ("revert", "edit"))),
                                   ids=sorted(chosen))
        assert all(db.get(r.id).content == r.content for r in records)
    finally:
        db.close()


def summary():
    sums = {}
    for row in evaluate():
        total = sums.setdefault((row["limit"], row["budget"], row["arm"]), Counter())
        total.update({key: row[key] for key in ("kept", "total", "complete", "irrelevant", "orphaned", "absent")})
    return sums


if __name__ == "__main__":
    print(json.dumps({str(k): v for k, v in summary().items()}, indent=2))
