"""Public Python 3.12 transfer fixture. No policy was tuned to these queries."""
from collections import Counter

from observatory.ams_delayed_write_budget_dev import (
    ARMS, FRACTIONS, Packet, SEEDS, admit, score, stream,
)

DOC = "https://docs.python.org/3.12/library/"
ROWS = (
    ("framing", "json", "Repetir json.dump sobre un solo archivo no genera un JSON válido porque JSON no delimita documentos por sí mismo."),
    ("strings", "json", "json.dump escribe cadenas de texto; el destino debe poder recibir str, no solo bytes."),
    ("unicode", "json", "Con ensure_ascii desactivado se pueden emitir directamente caracteres no ASCII."),
    ("backup", "sqlite3", "La copia de SQLite con Connection.backup funciona incluso si otros clientes acceden a la base."),
    ("pages", "sqlite3", "El parámetro pages de SQLite backup fija cuántas páginas copia en cada iteración."),
    ("dump", "sqlite3", "SQLite iterdump genera instrucciones SQL y permite exportar una base en memoria para restaurarla."),
    ("rename", "pathlib", "Path.rename con destino existente puede sustituir un archivo en Unix, pero en Windows lanza FileExistsError."),
    ("replace", "pathlib", "Path.replace sustituye un archivo o directorio vacío que ya esté en el destino."),
    ("relative", "pathlib", "En Path.rename y Path.replace, el destino relativo se interpreta desde el directorio de trabajo."),
    ("dedent", "textwrap", "textwrap.dedent quita el margen en blanco común al principio de todas las líneas."),
    ("tabs", "textwrap", "Para textwrap.dedent, las tabulaciones y los espacios no se consideran equivalentes."),
    ("shorten", "textwrap", "textwrap.shorten colapsa espacios y elimina palabras finales para que quepa el marcador."),
)

QUESTIONS = (
    ("append", "¿Por qué varios json.dump en el mismo archivo fallan y hay que abrirlo como texto?", {"framing", "strings"}),
    ("backup", "Si otros clientes siguen usando SQLite, ¿se puede copiar la base página por página?", {"backup", "pages"}),
    ("portable", "Qué comando exporta SQL en memoria y qué método serializa objetos como texto", {"dump", "strings"}),
    ("windows", "Path rename falla en Windows si existe el destino; cómo sustituir un archivo ya existente", {"rename", "replace"}),
    ("relative", "Con Path.replace, desde qué directorio se interpreta el destino relativo", {"relative"}),
    ("margin", "Quitar margen común al principio de líneas: cuenta igual tabulaciones y espacios", {"dedent", "tabs"}),
    ("shorten", "Cómo acortar eliminando palabras al final y cómo conservar caracteres Unicode en JSON", {"shorten", "unicode"}),
)

PACKETS = tuple(Packet(str(i), str(i), DOC + section + ".html", text)
                for i, (_, section, text) in enumerate(ROWS))
GOLD = {p.event: row[0] for p, row in zip(PACKETS, ROWS, strict=True)}
SIZE = sum(len(p.wire) for p in PACKETS)


def evaluate_transfer():
    out = {}
    for replay in (False, True):
        for fraction in FRACTIONS:
            budget = SIZE * fraction // 100
            for arm in (*ARMS, "source-balance"):
                result = Counter()
                for seed in SEEDS:
                    kept = admit(stream(seed, replay, PACKETS), arm, budget)
                    cost = sum(len(p.wire) for p in kept)
                    assert arm == "save-all" or cost <= budget
                    result.update(score(kept, QUESTIONS, GOLD))
                    result.update(bytes=cost)
                out[replay, fraction, arm] = result
    return out


if __name__ == "__main__":
    for key, result in evaluate_transfer().items():
        print(key, dict(result))
