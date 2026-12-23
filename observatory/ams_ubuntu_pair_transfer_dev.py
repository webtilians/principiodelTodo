"""Frozen AMS rules on a separate Ubuntu corpus, not model-answer evaluation."""
from collections import Counter
from datetime import datetime

from observatory.ams_revision_pair_budget_dev import Revision, SEEDS, stream
from observatory.ams_revision_read_pair_dev import BUDGETS, choose
from observatory.ams_rank_replays_dev import ranking_store
from src.infinito3.types import MemoryKind, MemoryRecord

HUB = "https://discourse.ubuntu.com/t/"
MAIL = "https://lists.ubuntu.com/archives/"
A1 = MAIL + "ubuntu-announce/2024-August/000304.html"
A2 = MAIL + "ubuntu-announce/2025-February/000308.html"
J5 = MAIL + "ubuntu-announce/2024-September/000305.html"
HWE = "https://ubuntu.com/kernel/lifecycle"
ROWS = (
    ("n1-delay", "noble-one", HUB + "ubuntu-24-04-1-point-release-delayed-until-august-29/47110",
     "Ubuntu aplazó dos semanas 24.04.1 Noble para mejorar la experiencia de actualizar desde 22.04; nueva fecha prevista 29 de agosto de 2024."),
    ("n1-done", "noble-one", A1,
     "Canonical anunció el lanzamiento de Ubuntu 24.04.1 Noble el 29 de agosto de 2024 para Desktop, Server y Cloud."),
    ("j5-delay", "jammy-five", HUB + "ubuntu-22-04-5-final-point-release-delayed-until-september-12/47480",
     "El retraso de Ubuntu Noble 24.04.1 creó un solapamiento con el hito Jammy 22.04.5, que pasó al 12 de septiembre de 2024."),
    ("j5-done", "jammy-five", J5, "Ubuntu anunció el lanzamiento de 22.04.5 Jammy LTS el 12 de septiembre de 2024."),
    ("n2-delay", "noble-two", MAIL + "ubuntu-release/2025-February/006310.html",
     "El equipo retrasó Ubuntu 24.04.2 a febrero 20 de 2025 porque algunas imágenes no incluían el kernel HWE."),
    ("n2-done", "noble-two", A2, "Ubuntu publicó 24.04.2 LTS Noble el 20 de febrero de 2025."),
    ("upgrade", "", A1, "Ubuntu 22.04 LTS recibiría la oferta automática de pasar a 24.04.1 desde Update Manager."),
    ("kernel", "", HWE, "La rama HWE de Ubuntu 22.04.5 Jammy usa el kernel 6.8."),
    ("base", "", MAIL + "ubuntu-announce/2024-April/000301.html",
     "Ubuntu 24.04 Noble llegó el 25 de abril de 2024 con GNOME 46 en escritorio."),
)
CASES = (
    ("revision", "Qué cambió en 24.04.1 por la actualización y cuándo fue su anuncio de lanzamiento", {"n1-delay", "n1-done"}),
    ("revision", "Qué retrasó el hito de 22.04.5 frente al calendario y cuándo se lanzó", {"j5-delay", "j5-done"}),
    ("revision", "¿Qué cambió en 24.04.2 por falta del kernel y cuándo se publicó?", {"n2-delay", "n2-done"}),
    ("mixed", "Qué cambió en el lanzamiento de 24.04.1 y cómo se ofreció actualizar desde 22.04", {"n1-delay", "n1-done", "upgrade"}),
    ("mixed", "Por qué 22.04.5 cambió de fecha y qué núcleo trae su rama de habilitación", {"j5-delay", "kernel"}),
    ("mixed", "Qué pasó con 24.04.2 y qué entorno usaba la primera edición Noble", {"n2-delay", "n2-done", "base"}),
    ("mixed", "Qué cambió en el calendario Jammy 22.04.5 tras el aplazamiento de 24.04.1", {"j5-delay", "n1-delay"}),
    ("single", "Ubuntu 22.04 LTS Update Manager ofrece actualizar a qué versión", {"upgrade"}),
    ("single", "Qué kernel HWE usa Ubuntu Jammy 22.04.5", {"kernel"}),
    ("single", "Qué versión de GNOME llegó en Ubuntu Noble 24.04 original", {"base"}),
)
PACKETS = tuple(Revision(rid, rid, source, body, group) for rid, group, source, body in ROWS)


def evaluate_transfer():
    out = {}
    groups = {r.group: tuple(p for p in PACKETS if r.group == p.group) for r in PACKETS if r.group}
    for seed in SEEDS:
        originals = stream(seed, originals=PACKETS)
        payload = {r.rid: r for r in originals}
        db = ranking_store([MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                        created_at=datetime(2026, 12, 16), content=r.body,
                                        metadata={"source": r.source}) for r in originals])
        try:
            for stratum, q, expected in CASES:
                ranked = [payload[m.id] for m in db.search(q, top_k=4, record_access=False)]
                for budget in BUDGETS:
                    for arm in ("hybrid", "pair", "lexical-guard"):
                        ids, size, lookups = choose(q, ranked, groups, budget, arm)
                        found = set(ids)
                        out.setdefault((budget, arm, stratum), Counter()).update(
                            recovered=len(expected & found), total=len(expected), complete=expected <= found,
                            bytes=size, lookups=lookups, queries=1)
            assert all(db.get(r.rid).content == r.body for r in originals)
        finally:
            db.close()
    return out


if __name__ == "__main__":
    for key, value in evaluate_transfer().items():
        print(key, dict(value))
