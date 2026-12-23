"""Private, turn-based rooms. A transaction checks the seat and turn before each update."""
import json
import os
import secrets
import sqlite3
from contextlib import closing, contextmanager

from .remote_accounts import _seal, _unseal
from .safety import SensitiveInformationFilter
from .types import SafetyLevel

INVITE = "roleplay-seat-v1"
INVITE_SECONDS = 24 * 3600


class Refused(ValueError):
    pass


def enabled():
    return os.environ.get("INFINITO_ROLEPLAY_ENABLED") == "1"


def check(ok, message="Mesa o personaje no disponible."):
    if not ok:
        raise Refused(message)


def words(value, size):
    check(isinstance(value, str) and 0 < len(value.strip()) <= size, "Texto vacío o demasiado largo.")
    check(SensitiveInformationFilter().inspect(value).level != SafetyLevel.FORBIDDEN,
          "El texto parece contener un secreto. No se ha guardado.")
    return value.strip()


def ready(room):
    return len(room["actions"]) == len(room["sheets"])


class Table:
    def __init__(self, accounts, grants, person, key):
        self.path = accounts.folder / "roleplay.db"
        self.library_folder = accounts.memory_folder(person)
        self.grants, self.person, self.key = grants, person, key

    @contextmanager
    def transaction(self, write):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS rooms(id TEXT PRIMARY KEY, body BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS seats(person TEXT, id TEXT, wrapped BLOB NOT NULL,"
                       " PRIMARY KEY(person,id))")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def label(self, rid):
        return f"roleplay-member:{rid}:{self.person}"

    def enroll(self, db, rid, key, member):
        check(db.execute("SELECT COUNT(*) FROM seats WHERE person=?", (self.person,)).fetchone()[0] < 30,
              "Límite de 30 mesas alcanzado.")
        wrapped = _seal(self.key, key + member.encode(), self.label(rid))
        db.execute("INSERT INTO seats VALUES(?,?,?)", (self.person, rid, wrapped))

    @staticmethod
    def save(db, room, key):
        data = json.dumps(room, ensure_ascii=False).encode()
        check(len(data) <= 2_000_000, "Mesa llena. Inicia un nuevo capítulo.")
        rid = room["id"]
        db.execute("INSERT OR REPLACE INTO rooms VALUES(?,?)", (rid, _seal(key, data, "roleplay:" + rid)))

    def load(self, db, rid, invite_key=None):
        check(isinstance(rid, str) and len(rid) == 24)
        member = None
        key = invite_key
        if key is None:
            row = db.execute("SELECT wrapped FROM seats WHERE person=? AND id=?", (self.person, rid)).fetchone()
            payload = row and _unseal(self.key, row[0], self.label(rid))
            check(payload)
            key, member = payload[:32], payload[32:].decode()
        row = db.execute("SELECT body FROM rooms WHERE id=?", (rid,)).fetchone()
        plain = row and _unseal(key, row[0], "roleplay:" + rid)
        check(plain)
        room = json.loads(plain)
        # A player the host released keeps their wrapped key, so the seat itself is what lets them in.
        check(member in (None, "gm") or member in room["owners"].values())
        return room, key, member

    def create(self, title, system, sheets, scene, turn=1, private=None):
        check(type(turn) is int and 1 <= turn <= 99999)
        check(isinstance(sheets, dict) and 1 <= len(sheets) <= 8, "Se necesitan de 1 a 8 personajes.")
        clean = {words(name, 50): words(sheet, 5000) for name, sheet in sheets.items()}
        check(len(clean) == len(sheets), "Nombres repetidos.")
        if private is not None:
            check(isinstance(private, dict) and private.keys() <= clean.keys())
            for value in private.values():
                words(value, 5000)
        rid, key = secrets.token_hex(12), secrets.token_bytes(32)
        room = dict(id=rid, title=words(title, 100), system=words(system, 80), sheets=clean,
                    turn=turn, scene=words(scene, 12000), owners={}, actions={}, invites={}, history=[],
                    private=private or {})
        with self.transaction(True) as db:
            self.enroll(db, rid, key, "gm")
            self.save(db, room, key)
        return rid

    def listing(self):
        with self.transaction(False) as db:
            out = []
            for rid, in db.execute("SELECT id FROM seats WHERE person=?", (self.person,)):
                try:
                    room, _, member = self.load(db, rid)
                except Refused:
                    continue
                out.append(dict(id=rid, title=room["title"], turn=room["turn"], gm=member == "gm",
                                ready=ready(room)))
            return out

    def assign(self, rid, name, invite=False):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm" and name in room["sheets"] and name not in room["owners"])
            code = None
            if invite:
                nonce = secrets.token_hex(12)
                room["invites"][name] = nonce
                code = self.grants.issue(INVITE, client_id="", account=self.person, seconds=INVITE_SECONDS,
                                         key=key, data={"id": rid, "nonce": nonce})
            else:
                room["invites"].pop(name, None)
                room["owners"][name] = me
            self.save(db, room, key)
            return code

    def release(self, rid, name):
        """Free a seat, for a player who lost their browser or left. Their confirmed action stays."""
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm" and name in room["owners"])
            del room["owners"][name]
            self.save(db, room, key)

    def join(self, code):
        check(isinstance(code, str) and 0 < len(code) <= 100)
        offer = self.grants.find(INVITE, code.strip())
        check(offer and offer["key"], "Invitación caducada o inválida.")
        rid = offer["data"]["id"]
        with self.transaction(True) as db:
            room, key, _ = self.load(db, rid, offer["key"])
            name = next((n for n, v in room["invites"].items() if v == offer["data"]["nonce"]), None)
            check(name and name not in room["owners"])
            row = db.execute("SELECT wrapped FROM seats WHERE person=? AND id=?", (self.person, rid)).fetchone()
            if row:
                payload = _unseal(self.key, row[0], self.label(rid))
                before = payload and payload[32:].decode()
                check(before != "gm" and before not in room["owners"].values(), "Ya participas en esta mesa.")
                db.execute("DELETE FROM seats WHERE person=? AND id=?", (self.person, rid))
            member = secrets.token_hex(12)
            self.enroll(db, rid, key, member)
            room["owners"][name] = member
            del room["invites"][name]
            self.save(db, room, key)
        self.grants.drop(code.strip())
        return rid

    def view(self, rid, master=False):
        with self.transaction(False) as db:
            room, _, me = self.load(db, rid)
        if master:
            check(me == "gm")
            return {k: room[k] for k in ("id", "title", "turn", "system", "sheets", "scene", "private")} | {
                "ready": ready(room), "actions": room["actions"] if ready(room) else {},
                "previous": room["history"][-1:]}
        mine = [n for n, owner in room["owners"].items() if owner == me]
        return {k: room[k] for k in ("id", "title", "system", "turn", "scene")} | {
            "gm": me == "gm", "mine": mine, "ready": ready(room),
            "players": {n: ("ready" if n in room["actions"] else "playing" if n in room["owners"] else "free")
                        for n in room["sheets"]},
            "sheets": {n: room["sheets"][n] for n in mine},
            "actions": {n: room["actions"][n] for n in mine if n in room["actions"]},
            "private": {n: room["private"][n] for n in mine if n in room["private"]},
            "history": [{"turn": h["turn"], "scene": h["scene"],
                         "private": {n: h["private"][n] for n in mine if n in h["private"]}}
                        for h in room["history"]]}

    def edit_sheet(self, rid, name, sheet):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(room["owners"].get(name) == me and not room["history"] and name not in room["actions"],
                  "La ficha se cerró con tu primera acción.")
            room["sheets"][name] = words(sheet, 5000)
            self.save(db, room, key)

    def submit(self, rid, turn, name, action):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(room["owners"].get(name) == me)
            check(type(turn) is int and room["turn"] == turn and name not in room["actions"],
                  "Turno cambiado o acción ya confirmada.")
            room["actions"][name] = words(action, 3000)
            self.save(db, room, key)

    def resolve(self, rid, turn, scene, private=None, sheets=None):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            check(type(turn) is int and room["turn"] == turn and ready(room), "Turno incompleto o ya resuelto.")
            for values in (private, sheets):
                if values is not None:
                    check(isinstance(values, dict) and values.keys() <= room["sheets"].keys())
                    for value in values.values():
                        words(value, 5000)
            room["history"].append({k: room[k] for k in ("turn", "scene", "actions", "private")})
            room["sheets"].update(sheets or {})
            room.update(turn=turn+1, scene=words(scene, 12000), actions={}, private=private or {})
            self.save(db, room, key)
        return {"id": rid, "turn": turn+1}
