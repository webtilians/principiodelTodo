"""The host's private PDF shelf. Only explicit room links are visible to the GM tools."""
import hashlib
import importlib.util
import json
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import unicodedata
from contextlib import closing, contextmanager
from pathlib import Path

from .remote_accounts import _seal, _unseal
from .remote_roleplay import Refused, check, words
from .safety import SensitiveInformationFilter
from .types import SafetyLevel

MAX_FILE = 32 << 20
KINDS = ("Aventura", "Campaña", "Reglamento", "Suplemento", "Mapa", "Ficha")
_WORKERS = threading.BoundedSemaphore(2)


def process(raw, number=0, edge=1600, crop=()):
    check(importlib.util.find_spec("pypdfium2") and importlib.util.find_spec("PIL"),
          "El servidor necesita el extra roleplay-pdf.")
    worker = Path(__file__).with_name("roleplay_pdf_worker.py")
    with _WORKERS:
        try:
            # Keep the package's types.py off the worker's top-level module path.
            launch = "import runpy,sys; sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name='__main__')"
            result = subprocess.run([sys.executable, "-B", "-c", launch, str(worker), str(number), str(edge),
                                     *map(str, crop)],
                                    input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        except subprocess.TimeoutExpired:
            raise Refused("El PDF excede el tiempo de lectura.") from None
    check(result.returncode == 0 and result.stdout,
          "PDF ilegible, protegido o demasiado complejo. Máximo 500 páginas.")
    return result.stdout


def folded(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c))


def title_from(filename):
    stem = re.split(r"[/\\]", filename)[-1].rsplit(".", 1)[0]
    stem = re.sub(r"^\d+[-_. ]*", "", stem).replace("_", " ")
    return re.sub(r"(?<=[a-záéíóúñ])(?=[A-ZÁÉÍÓÚÑ])", " ", stem).strip()[:130] or "Documento"


class Library:
    def __init__(self, table):
        self.table = table
        self.path = table.library_folder / "roleplay-pdf.db"

    @contextmanager
    def transaction(self, write=False):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("CREATE TABLE IF NOT EXISTS books(id TEXT PRIMARY KEY, digest TEXT UNIQUE,"
                       " meta BLOB, pages BLOB, pdf BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS links(room TEXT, book TEXT REFERENCES books(id)"
                       " ON DELETE CASCADE, PRIMARY KEY(room,book))")
            db.execute("CREATE TABLE IF NOT EXISTS covers(book TEXT PRIMARY KEY REFERENCES books(id)"
                       " ON DELETE CASCADE, jpeg BLOB)")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def decode(self, bid, part, data):
        plain = _unseal(self.table.key, data, f"rp-pdf:{bid}:{part}")
        check(plain is not None, "No se pudo abrir el documento.")
        return plain if part in ("pdf", "cover") else json.loads(plain)

    def add(self, raw, filename, system, kind):
        check(0 < len(raw) <= MAX_FILE and raw.startswith(b"%PDF-"), "Se requiere un PDF de hasta 32 MiB.")
        check(kind in KINDS)
        title, system = words(title_from(filename), 130), words(system, 80)
        digest = hashlib.sha256(raw).hexdigest()
        with self.transaction() as db:
            found = db.execute("SELECT id FROM books WHERE digest=?", (digest,)).fetchone()
            if found:
                return found[0], False
        pages = json.loads(process(raw))
        guard = SensitiveInformationFilter()
        for text in pages:
            check(guard.inspect(text).level != SafetyLevel.FORBIDDEN,
                  "Posible secreto en el texto. No se ha guardado.")
        bid = secrets.token_hex(12)
        meta = dict(id=bid, title=title, system=system, kind=kind, pages=len(pages),
                    searchable=sum(bool(p) for p in pages))

        def seal(part, value):
            data = value if part == "pdf" else json.dumps(value, ensure_ascii=False).encode()
            return _seal(self.table.key, data, f"rp-pdf:{bid}:{part}")

        with self.transaction(True) as db:
            check(db.execute("SELECT count(*) FROM books").fetchone()[0] < 200, "Biblioteca llena.")
            check(db.execute("SELECT coalesce(sum(length(pdf)),0) FROM books").fetchone()[0] + len(raw)
                  <= 1024**3, "Límite de 1 GiB por cuenta.")
            row = db.execute("INSERT OR IGNORE INTO books VALUES(?,?,?,?,?)",
                             (bid, digest, seal("meta", meta), seal("pages", pages), seal("pdf", raw)))
            if row.rowcount:
                return bid, True
            return db.execute("SELECT id FROM books WHERE digest=?", (digest,)).fetchone()[0], False

    def remove(self, bid):
        with self.transaction(True) as db:
            check(db.execute("DELETE FROM books WHERE id=?", (bid,)).rowcount)

    def link(self, rid, bid, attach):
        self.table.view(rid, master=True)
        with self.transaction(True) as db:
            check(db.execute("SELECT 1 FROM books WHERE id=?", (bid,)).fetchone())
            if attach:
                db.execute("INSERT OR IGNORE INTO links VALUES(?,?)", (rid, bid))
            else:
                db.execute("DELETE FROM links WHERE room=? AND book=?", (rid, bid))

    def catalog(self, rid=None, query="", *, linked_only=False):
        if rid is not None:
            self.table.view(rid, master=True)
        check(not linked_only or rid)
        check(isinstance(query, str) and len(query) <= 120)
        term = folded(query.strip())
        out = []
        with self.transaction() as db:
            links = {r[0] for r in db.execute("SELECT book FROM links WHERE room=?", (rid,))}
            for bid, data in db.execute("SELECT id,meta FROM books ORDER BY rowid DESC"):
                if linked_only and bid not in links:
                    continue
                meta = self.decode(bid, "meta", data)
                meta["linked"] = bid in links
                if term:
                    blob = db.execute("SELECT pages FROM books WHERE id=?", (bid,)).fetchone()[0]
                    hits = []
                    for i, body in enumerate(self.decode(bid, "pages", blob), 1):
                        text = " ".join(body.split())
                        index = folded(text).find(term)
                        if index >= 0:
                            hits.append({"page": i, "snippet": text[max(0, index-60):index+130]})
                        if len(hits) == 3:
                            break
                    if not hits and term not in folded(" ".join(meta[k] for k in ("title", "kind", "system"))):
                        continue
                    meta["hits"] = hits
                out.append(meta)
        return out

    def cover(self, bid):
        with self.transaction() as db:
            row = db.execute("SELECT jpeg FROM covers WHERE book=?", (bid,)).fetchone()
            if row:
                return self.decode(bid, "cover", row[0])
            row = db.execute("SELECT pdf FROM books WHERE id=?", (bid,)).fetchone()
            check(row)
            raw = self.decode(bid, "pdf", row[0])
        jpeg = process(raw, 1, 280)
        with self.transaction(True) as db:
            db.execute("INSERT OR IGNORE INTO covers SELECT id,? FROM books WHERE id=?",
                       (_seal(self.table.key, jpeg, f"rp-pdf:{bid}:cover"), bid))
        return jpeg

    def unlink_room(self, rid):
        with self.transaction(True) as db:
            db.execute("DELETE FROM links WHERE room=?", (rid,))

    def illustration(self, rid, bid, number, crop=None):
        """A linked page, or the part of it inside crop, rendered for the players to see."""
        if crop:
            check(len(crop) == 4 and all(type(x) is int and 0 <= x <= 100 for x in crop)
                  and crop[2] - crop[0] >= 5 and crop[3] - crop[1] >= 5, "Recorte no válido.")
        self.read(bid, number, rid=rid)  # master and link checks, and the page number
        with self.transaction() as db:
            raw = self.decode(bid, "pdf", db.execute("SELECT pdf FROM books WHERE id=?", (bid,)).fetchone()[0])
        return process(raw, number, 1400, crop or ())

    def read(self, bid, number, *, rid=None):
        if rid is not None:
            self.table.view(rid, master=True)
        with self.transaction() as db:
            if rid is not None:
                check(db.execute("SELECT 1 FROM links WHERE room=? AND book=?", (rid, bid)).fetchone())
            row = db.execute("SELECT meta,pages,pdf FROM books WHERE id=?", (bid,)).fetchone()
            check(row)
            meta = self.decode(bid, "meta", row[0])
            check(type(number) is int and 1 <= number <= meta["pages"], "Página fuera de rango.")
            body = self.decode(bid, "pages", row[1])[number-1]
            raw = self.decode(bid, "pdf", row[2])
        return meta, body, process(raw, number)
