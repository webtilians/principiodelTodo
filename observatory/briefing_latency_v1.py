"""Frozen synthetic fixture and paired timing harness for briefing latency V1."""
from __future__ import annotations

import argparse
import cProfile
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import pstats
import random
import statistics
import time

from src.infinito3.mcp_server import AgentMemory, BRIEFINGS
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus

NOW = datetime(2026, 12, 20, 15, tzinfo=timezone.utc)
SEEDS = (20261220, 20261221)
TIMING_SEED = 20261222
# Explicit UTC offsets keep datetime.fromisoformat compatible with Python 3.10.
WINDOWS = (("default", None), ("midnight", "2026-12-20T00:00:00+00:00"),
           ("empty", "2026-12-21T00:00:00+00:00"))
SCOPES = (("global", None), ("atlas", "Atlas"), ("missing", "NoSuchProject"))
SUBJECTS = ("entrega material campaña", "reunión logística presentación", "presupuesto ilustración impresión",
            "revisión diseño aplicación", "contrato montaje exposición", "sesión fotografía catálogo",
            "publicación documentación técnica", "registro entrenamiento bicicleta", "reserva sala concierto",
            "informe análisis resultados", "preparación inventario almacén", "configuración pruebas integración")


def fixture(seed: int, n: int) -> AgentMemory:
    """Real SQLite storage, no LLM, deterministic independently of the wall clock."""
    rng = random.Random(seed)
    mem = AgentMemory(":memory:")
    for i in range(n):
        project = rng.choices(("Atlas", "Orion", "Lumen", None), (52, 18, 12, 18))[0]
        kind = rng.choice(("fact", "decision", "agreement", "proposal", "assumption", "to_verify"))
        topic = rng.choice(SUBJECTS)
        key = rng.randrange(1, max(n // 4, 25))
        value = rng.randrange(1, 25)
        content = (f"{topic} tarea{key} etapa{key} confirmado el {value} de diciembre. "
                   f"El equipo revisará materiales, horarios y requisitos de la actividad. "
                   f"Se conserva la versión de referencia y el detalle del seguimiento.")
        if i < 30:
            project = "Atlas" if i < 25 else "Orion"
            kind = "pending"
            content = f"expediente{i} documentación{i} obligación{i} compromiso{i} revisar{i}."
        elif i < 36:  # oldest-first closure candidate, some same-time writes
            project = "Atlas"
            kind = "fact"
            j = i - 30
            content = f"expediente{j} documentación{j} obligación{j} compromiso{j} revisar{j} completado."
        elif i in (36, 37, 38, 39, 40, 41):
            project = "Atlas"
            content = ("La entrega del logotipo es el 15 de noviembre.", "la ENTREGA del logótipo es el 15 de noviembre!",
                       "La entrega del logotipo pasa al 20 de noviembre.",
                       "Acme aprueba el presupuesto de 3.000 euros.", "Acme rechaza el presupuesto de 3.000 euros.",
                       "Marta no quiere el vídeo en vertical.")[i - 36]
        elif i % 11 == 0:
            content = f"No {content}"
        if project is None and i % 3 == 0:
            content = "Atlas " + content
        if i == n - 2:
            content = "Marta quiere el vídeo en vertical."
            project = "Atlas"
        if i == n - 1:
            content = "La entrega del logotipo pasa al 28 de noviembre."
            project = "Atlas"
        if i < 42:
            saved = NOW.replace(tzinfo=None) - timedelta(days=70, minutes=(42 - i) // 2)
        elif i >= n - 32:
            saved = NOW.replace(tzinfo=None) - timedelta(minutes=(n - i) // 2)
        else:
            saved = NOW.replace(tzinfo=None) - timedelta(days=rng.randrange(2, 60), minutes=rng.randrange(60))
        said = saved.date().isoformat()
        if i % 17 == 0:
            said = (saved - timedelta(days=70)).date().isoformat()  # imported old messages
        metadata = {"kind": kind, "said_at": said, "author": ("Alpha", "Beta", "Gamma")[i % 3],
                    "source": f"synthetic source {i % 7}"}
        if project:
            metadata["project"] = project
        mem.store.add(MemoryRecord(content=content, kind=MemoryKind.SEMANTIC, importance=.5,
                                   metadata=metadata, id=f"00000000-0000-4000-8000-{i:012x}", created_at=saved,
                                   status=MemoryStatus.SUPERSEDED if i == 38 else MemoryStatus.ACTIVE,
                                   supersedes_id="00000000-0000-4000-8000-000000000025" if i == 39 else None),
                      alone=True)
    return mem


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def equivalence():
    hashes = {}
    for seed in SEEDS:
        mem = fixture(seed, 192)
        try:
            for moment in BRIEFINGS:
                for scope, project in SCOPES:
                    for window, since in WINDOWS:
                        key = f"{seed}/{moment}/{scope}/{window}"
                        hashes[key] = digest(mem.briefing(moment, project, since, NOW))
            hashes[f"{seed}/invalid_moment"] = digest(mem.briefing("wrong", now=NOW))
            hashes[f"{seed}/invalid_since"] = digest(mem.briefing(since="not a date", now=NOW))
        finally:
            mem.close()
    return hashes


def benchmark():
    results = {}
    for n, scenarios in ((512, (("global_recent", None, None),)),
                         (4800, (("scoped_empty", "Atlas", WINDOWS[2][1]),
                                 ("scoped_recent", "Atlas", None), ("global_recent", None, None)))):
        mem = fixture(TIMING_SEED, n)
        try:
            for label, project, since in scenarios:
                values, hashes = [], []
                for _ in range(3):
                    start = time.perf_counter()
                    answer = mem.briefing("morning", project, since, NOW)
                    values.append(round((time.perf_counter() - start) * 1000, 3))
                    hashes.append(digest(answer))
                assert len(set(hashes)) == 1
                results[f"{n}/{label}"] = {"ms": values, "median_ms": statistics.median(values),
                                           "sha256": hashes[0], "characters": len(answer),
                                           "active_scope": len(mem._active(project))}
                print(f"{n}/{label}: {values}", flush=True)
            if n == 4800:
                profiler = cProfile.Profile()
                profiler.runcall(mem.briefing, "morning", "Atlas", None, NOW)
                stats = pstats.Stats(profiler)
                profile = [{"fn": fn[2], "file": Path(fn[0]).name, "calls": v[1],
                            "self_s": round(v[2], 6), "cum_s": round(v[3], 6)}
                           for fn, v in sorted(stats.stats.items(), key=lambda item: -item[1][3])[:20]]
        finally:
            mem.close()
    return results, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hashes = equivalence()
    print(f"Equivalence fixture: {len(hashes)}", flush=True)
    timings, profile = benchmark()
    args.out.write_text(json.dumps({"equivalence": hashes, "timings": timings, "profile": profile}, indent=2)
                        + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
