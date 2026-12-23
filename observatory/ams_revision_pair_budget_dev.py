"""DEV protocol: can preserving linked revision pairs help unseen questions?

Freeze two actual wire caps (60/80%), eight delivery orders, hybrid top-4,
no injected duplicates. Equal metadata and payload charges for every arm.
Only prefer pair-aware if both paired and unpaired retrieval do not regress
and at least one improves against both bounded baselines. No product gate.
"""
from collections import Counter
from dataclasses import dataclass
import json

from observatory.ams_delayed_write_budget_dev import Packet, SEEDS, admit, score, stream

DOC = "https://docs.python.org/3.13/library/"
ROWS = (
    ("glob-old", "glob", "pathlib", "Antes de Python 3.13, Path.glob omitía errores OSError de escaneo en algunos casos, pero no en todos."),
    ("glob-new", "glob", "pathlib", "Python 3.13: Path.glob omite todos los OSError del escaneo; por ejemplo, no propaga PermissionError al acceder a un directorio."),
    ("utc-old", "utc", "datetime", "datetime.utcnow entrega la fecha UTC sin tzinfo, es decir, un datetime ingenuo."),
    ("utc-new", "utc", "datetime", "Desde Python 3.12 utcnow está obsoleto; datetime.now con UTC proporciona la fecha con zona."),
    ("sql-old", "sql", "sqlite3", "En la gestión heredada de transacciones SQLite, isolation_level controla la apertura implícita de transacciones."),
    ("sql-new", "sql", "sqlite3", "Desde Python 3.12 sqlite3 recomienda controlar transacciones mediante Connection.autocommit."),
    ("walk", "", "pathlib", "Path.walk con follow_symlinks falso devuelve enlaces a directorios entre los nombres de archivos."),
    ("replace", "", "pathlib", "Path.replace reemplaza un archivo o directorio vacío que exista como destino."),
    ("backup", "", "sqlite3", "Connection.backup de SQLite funciona aunque otros clientes estén accediendo a la base."),
    ("text", "", "json", "json.dump entrega cadenas str; el destino necesita admitir escritura de texto."),
    ("json", "", "json", "Repetir json.dump con objetos independientes en el mismo archivo produce un JSON inválido porque no hay delimitación de documentos."),
    ("timestamp", "", "datetime", "datetime.fromtimestamp admite un timestamp POSIX y una zona horaria opcional."),
)
QUESTIONS = {
    "paired": (
        ("glob", "Qué cambió en 3.13 en errores de permiso de Path.glob y cómo se comportaba antes", {"glob-old", "glob-new"}),
        ("utc", "Por qué utcnow no tiene zona y qué API UTC se recomienda desde 3.12", {"utc-old", "utc-new"}),
        ("sql", "Cuál es el control nuevo de transacciones SQLite y cómo funcionaba isolation_level", {"sql-old", "sql-new"}),
    ),
    "unpaired": (
        ("walk", "Dónde aparecen los enlaces a directorios con Path.walk cuando no sigue enlaces", {"walk"}),
        ("replace", "Puede Path.replace sustituir un directorio vacío", {"replace"}),
        ("backup", "Puedo copiar SQLite con Connection.backup mientras otros clientes acceden", {"backup"}),
        ("json", "Varios json.dump seguidos forman un JSON y qué tipo de destino necesitan", {"json", "text"}),
        ("timestamp", "Convierte datetime.fromtimestamp un timestamp POSIX con zona", {"timestamp"}),
    ),
}


@dataclass(frozen=True)
class Revision(Packet):
    group: str

    @property
    def wire(self):
        return json.dumps((self.rid, self.event, self.source, self.body, self.group),
                          ensure_ascii=False, separators=(",", ":")).encode("utf-8")


PACK = tuple(Revision(label, label, DOC + section + ".html", text, pair)
             for label, pair, section, text in ROWS)
COST = sum(len(p.wire) for p in PACK)
GOLD = {p.event: p.event for p in PACK}


def pair_guard(packets, budget):
    kept = []
    used = 0
    for p in packets:
        wire = len(p.wire)
        if wire > budget:
            continue
        kept.append(p)
        used += wire
        while used > budget:
            grouped = Counter(a.group for a in kept if a.group)
            idx = next((i for i, a in enumerate(kept) if not a.group or grouped[a.group] == 1), None)
            if idx is not None:
                used -= len(kept.pop(idx).wire)
            else:
                oldest_group = kept[0].group
                used -= sum(len(a.wire) for a in kept if a.group == oldest_group)
                kept = [a for a in kept if a.group != oldest_group]
        assert used == sum(len(a.wire) for a in kept)
    return tuple(kept)


def evaluate_pairs():
    totals = {}
    for frac in (60, 80):
        budget = COST * frac // 100
        for arm in ("save-all", "recent", "source-balance", "pair-guard"):
            for seed in SEEDS:
                seen = stream(seed, originals=PACK)
                selected = pair_guard(seen, budget) if arm == "pair-guard" else admit(seen, arm, budget)
                actual = sum(len(p.wire) for p in selected)
                assert actual <= budget or arm == "save-all"
                groups = Counter(p.group for p in selected if p.group)
                for stratum, queries in QUESTIONS.items():
                    subtotal = totals.setdefault((frac, arm, stratum), Counter())
                    subtotal.update(score(selected, queries, GOLD))
                    subtotal.update(bytes=actual, complete_pairs=sum(v == 2 for v in groups.values()))
    return totals


if __name__ == "__main__":
    for key, result in evaluate_pairs().items():
        print(key, dict(result))
