"""Private, turn-based rooms. A transaction checks the seat and turn before each update."""
import base64
import binascii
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
CHAT_KEPT = 100
LINK_SECONDS = 30 * 86400
AVATAR_BYTES = 60_000
AVATAR_PREFIX = "data:image/jpeg;base64,"
IMAGES_KEPT = 12
# A picture the host sends must fit the web server's 256 KB request limit once encoded.
UPLOAD_BYTES = 150_000
IMAGE_BYTES = 600_000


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


def playing(room):
    """Started, and past the opening scene. Rooms made with their characters never had a lobby."""
    return room.get("started", True) and not room.get("opening")


def ready(room):
    return bool(room["sheets"]) and playing(room) and len(room["actions"]) == len(room["sheets"])


def picture(data, limit=AVATAR_BYTES):
    """A small JPEG sent as a data URL (the page shrinks it first), kept as its base64 text."""
    check(isinstance(data, str) and data.startswith(AVATAR_PREFIX) and len(data) <= limit * 3 // 2,
          "Imagen no válida.")
    text = data[len(AVATAR_PREFIX):]
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise Refused("Imagen no válida.") from None
    check(raw.startswith(b"\xff\xd8\xff") and len(raw) <= limit, "Imagen no válida.")
    return text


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
            db.execute("CREATE TABLE IF NOT EXISTS images(room TEXT, n INTEGER, body BLOB NOT NULL,"
                       " PRIMARY KEY(room,n))")
            db.execute("CREATE TABLE IF NOT EXISTS map_events(room TEXT, map TEXT, seq INTEGER, body BLOB NOT NULL,"
                       " PRIMARY KEY(room,map,seq))")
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
        check(member in (None, "gm") or member in room["owners"].values() or member in room.get("members", ()))
        return room, key, member

    def create(self, title, system, sheets, scene, turn=1, private=None):
        check(type(turn) is int and 1 <= turn <= 99999)
        check(isinstance(sheets, dict) and len(sheets) <= 8, "Como mucho 8 personajes.")
        clean = {words(name, 50): words(sheet, 5000) for name, sheet in sheets.items()}
        check(len(clean) == len(sheets), "Nombres repetidos.")
        if private is not None:
            check(isinstance(private, dict) and private.keys() <= clean.keys())
            for value in private.values():
                words(value, 5000)
        rid, key = secrets.token_hex(12), secrets.token_bytes(32)
        room = dict(id=rid, title=words(title, 100), system=words(system, 80), sheets=clean,
                    turn=turn, scene=words(scene, 12000), owners={}, actions={}, invites={}, history=[],
                    private=private or {}, started=bool(sheets))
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
        """Take a one-use seat invitation, or enter through the room's public link to make a character."""
        check(isinstance(code, str) and 0 < len(code) <= 100)
        code = code.strip()
        offer = self.grants.find(INVITE, code)
        check(offer and offer["key"], "Invitación caducada o inválida.")
        rid, public = offer["data"]["id"], offer["data"].get("open")
        with self.transaction(True) as db:
            room, key, _ = self.load(db, rid, offer["key"])
            if public:
                check(room.get("link") == code, "Invitación caducada o inválida.")
                name = None
            else:
                name = next((n for n, v in room["invites"].items() if v == offer["data"]["nonce"]), None)
                check(name and name not in room["owners"])
            row = db.execute("SELECT wrapped FROM seats WHERE person=? AND id=?", (self.person, rid)).fetchone()
            if row:
                payload = _unseal(self.key, row[0], self.label(rid))
                before = payload and payload[32:].decode()
                inside = before == "gm" or before in room["owners"].values() or before in room.get("members", ())
                if public and inside:
                    return rid
                check(not inside, "Ya participas en esta mesa.")
                db.execute("DELETE FROM seats WHERE person=? AND id=?", (self.person, rid))
            member = secrets.token_hex(12)
            self.enroll(db, rid, key, member)
            if public:
                waiting = [m for m in room.get("members", ()) if m not in room["owners"].values()]
                check(len(waiting) + len(room["sheets"]) < 8, "La mesa está completa.")
                room["members"] = room.get("members", []) + [member]
            else:
                room["owners"][name] = member
                del room["invites"][name]
            self.save(db, room, key)
        if not public:
            self.grants.drop(code)
        return rid

    def share(self, rid, on=True):
        """Open, replace or close the room's public link. Closing also drops those who never made a character."""
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            room.pop("link", None)
            room["members"] = [m for m in room.get("members", ()) if m in room["owners"].values()]
            if on:
                room["link"] = self.grants.issue(INVITE, client_id="", account=self.person, seconds=LINK_SECONDS,
                                                 key=key, data={"id": rid, "open": True})
            self.save(db, room, key)

    def add_character(self, rid, name, sheet, about="", avatar=""):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm" or me not in room["owners"].values(), "Ya tienes personaje.")
            name = words(name, 50)
            check(name not in room["sheets"], "Ya hay un personaje con ese nombre.")
            check(len(room["sheets"]) < 8, "La mesa está completa.")
            room["sheets"][name] = words(sheet, 5000)
            room["owners"][name] = me
            if me == "gm":  # the next character the host writes gets new dice
                room.get("dice", {}).pop(me, None)
            if about:
                room.setdefault("about", {})[name] = words(about, 120)
            if avatar:
                room.setdefault("avatars", {})[name] = picture(avatar)
            self.save(db, room, key)

    def dice(self, rid, throw):
        """The dice of the character this member is making. throw(held) adds to them; it never replaces one."""
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            held = room.get("dice", {}).get(me, {})
            made = throw(held)
            if made != held:
                room.setdefault("dice", {})[me] = made
                self.save(db, room, key)
            return made

    def remove_character(self, rid, name):
        """Undo a character before the story begins, to make it again."""
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(room["owners"].get(name) == me and not room.get("started", True),
                  "La partida ya ha empezado.")
            for part in ("sheets", "owners", "about", "avatars", "private"):
                room.get(part, {}).pop(name, None)
            self.save(db, room, key)

    def take(self, rid, name):
        """Someone who came in through the public link picks a character that was already written."""
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(name in room["sheets"] and name not in room["owners"] and me not in room["owners"].values())
            room["invites"].pop(name, None)
            room["owners"][name] = me
            self.save(db, room, key)

    def set_avatar(self, rid, name, data):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(name in room["sheets"] and (me == "gm" or room["owners"].get(name) == me))
            room.setdefault("avatars", {})[name] = picture(data)
            self.save(db, room, key)

    def avatar(self, rid, name):
        with self.transaction(False) as db:
            room, _, _ = self.load(db, rid)
        text = room.get("avatars", {}).get(name)
        check(text)
        return base64.b64decode(text)

    def show_image(self, rid, jpeg, caption):
        """Put a picture on the table for everyone. Only the newest ones are kept."""
        check(isinstance(jpeg, bytes) and jpeg.startswith(b"\xff\xd8\xff") and len(jpeg) <= IMAGE_BYTES,
              "Imagen no válida o demasiado grande.")
        caption = words(caption, 200)
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            n = room.get("image_count", 0) + 1
            room["image_count"] = n
            images = room.get("images", []) + [dict(n=n, caption=caption, turn=room["turn"])]
            for old in images[:-IMAGES_KEPT]:
                db.execute("DELETE FROM images WHERE room=? AND n=?", (rid, old["n"]))
            room["images"] = images[-IMAGES_KEPT:]
            db.execute("INSERT INTO images VALUES(?,?,?)", (rid, n, _seal(key, jpeg, f"roleplay-image:{rid}:{n}")))
            self.save(db, room, key)
        return n

    def hide_image(self, rid, n):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm" and any(i["n"] == n for i in room.get("images", [])))
            room["images"] = [i for i in room["images"] if i["n"] != n]
            db.execute("DELETE FROM images WHERE room=? AND n=?", (rid, n))
            self.save(db, room, key)

    def image(self, rid, n):
        with self.transaction(False) as db:
            _, key, _ = self.load(db, rid)
            row = db.execute("SELECT body FROM images WHERE room=? AND n=?", (rid, n)).fetchone()
        plain = row and _unseal(key, row[0], f"roleplay-image:{rid}:{n}")
        check(plain)
        return plain

    def delete(self, rid):
        """The host throws the game away: scenes, characters, chat, pictures and seats. The books stay."""
        with self.transaction(True) as db:
            _, _, me = self.load(db, rid)
            check(me == "gm")
            for part, column in (("images", "room"), ("map_events", "room"), ("seats", "id"), ("rooms", "id")):
                db.execute(f"DELETE FROM {part} WHERE {column}=?", (rid,))

    @staticmethod
    def events(db, rid, key, mid):
        rows = db.execute("SELECT seq,body FROM map_events WHERE room=? AND map=? ORDER BY seq", (rid, mid))
        out = []
        for seq, body in rows.fetchall():
            plain = _unseal(key, body, f"roleplay-map:{rid}:{mid}:{seq}")
            check(plain, "El mapa está dañado.")
            out.append(json.loads(plain))
        return out

    def write_events(self, db, room, key, mid, ops, expected, op_id, create=False):
        """Append one batch. A repeated op_id answers with its version; a stale expected version is refused."""
        from . import remote_roleplay_map as maps
        rid, mid, op_id = room["id"], maps.identifier(mid), maps.identifier(op_id)
        check(create or mid in room.get("maps", {}), "Ese mapa no existe.")
        events = self.events(db, rid, key, mid)
        for seq, event in enumerate(events, 1):
            if event["op_id"] == op_id:
                return seq
        check(type(expected) is int and expected == len(events),
              f"El mapa ha cambiado: está en la versión {len(events)}. Vuelve a leerlo.")
        check(len(events) < maps.EVENTS_KEPT, "El mapa ha llegado a su límite de cambios.")
        characters = sorted(room["sheets"])
        check(isinstance(ops, list) and all(isinstance(op, dict) for op in ops), "Operaciones no válidas.")
        event = dict(op_id=op_id, turn=room["turn"], characters=characters, ops=ops)
        state = maps.fold(events + [event], characters)  # refuses the whole batch if any operation is wrong
        data = json.dumps(event, ensure_ascii=False).encode()
        check(len(data) <= 100_000, "Demasiados cambios de una vez.")
        seq = len(events) + 1
        db.execute("INSERT INTO map_events VALUES(?,?,?,?)",
                   (rid, mid, seq, _seal(key, data, f"roleplay-map:{rid}:{mid}:{seq}")))
        room.setdefault("maps", {})[mid] = state["name"]
        return seq

    def create_map(self, rid, mid, name, width, height, ops=None, unit="m", square=1.5, op_id="create"):
        sheet = dict(op="map", name=words(name, 80), width=width, height=height, unit=unit, square=square)
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            check(mid not in room.get("maps", {}) or any(
                e["op_id"] == op_id for e in self.events(db, rid, key, mid)), "Ya existe un mapa con ese nombre.")
            check(mid in room.get("maps", {}) or len(room.get("maps", {})) < 20, "Demasiados mapas.")
            seq = self.write_events(db, room, key, mid, [sheet, *(ops or [])], 0, op_id, create=True)
            self.save(db, room, key)
        return dict(map_id=mid, version=seq)

    def update_map(self, rid, mid, expected_version, ops, op_id):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            seq = self.write_events(db, room, key, mid, ops, expected_version, op_id)
            self.save(db, room, key)
        return dict(map_id=mid, version=seq)

    def map(self, rid, mid, version=0, master=False, character=""):
        """A map as the master sees it, or as some characters do: the caller's own, or the one asked for by the
        master. The filter is applied here, before anything leaves the server."""
        from . import remote_roleplay_map as maps
        with self.transaction(False) as db:
            room, key, me = self.load(db, rid)
            check(not (master or character) or me == "gm")
            check(mid in room.get("maps", {}), "Ese mapa no existe.")
            events = self.events(db, rid, key, mid)
        check(type(version) is int and 0 <= version <= len(events), "Esa versión no existe.")
        version = version or len(events)
        state = maps.fold(events[:version], sorted(room["sheets"]))
        mine = [character] if character else [n for n, owner in room["owners"].items() if owner == me]
        check(not character or character in room["sheets"], "Personaje desconocido.")
        out = maps.view(state, None if master else mine, mine)
        history = [dict(version=i, turn=e["turn"], changes=len(e["ops"])) for i, e in enumerate(events, 1)]
        return dict(out, map_id=mid, version=version, latest=len(events), history=history), state

    def maps(self, rid, master=False):
        """The maps this person has something to see on, with their current versions."""
        with self.transaction(False) as db:
            room, _, me = self.load(db, rid)
        out = []
        for mid in room.get("maps", {}):
            seen, _ = self.map(rid, mid, master=master and me == "gm")
            if seen["master"] or seen["items"]:
                out.append(dict(map_id=mid, name=seen["name"], version=seen["version"]))
        return out

    def request_rolls(self, rid, turn, specs):
        """Ask for rolls in the current turn. A repeated id changes nothing. A roll for nobody's character is
        made at once, by the server."""
        from . import remote_roleplay_play as play
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            check(type(turn) is int and room["turn"] == turn, "El turno ha cambiado. Vuelve a leer la mesa.")
            check(isinstance(specs, list) and 0 < len(specs) <= 12, "Pide entre 1 y 12 tiradas.")
            rolls, out = room.get("rolls", []), []
            for spec in specs:
                clean = dict(play.request(spec, room["sheets"]), turn=turn)
                found = next((x for x in rolls if (x["turn"], x["id"]) == (turn, clean["id"])), None)
                if not found:
                    found = clean if clean["character"] else play.roll(clean)
                    rolls.append(found)
                out.append(found)
            check(sum("dice" not in x for x in rolls) <= 40, "Demasiadas tiradas pendientes.")
            done = [x for x in rolls if "dice" in x][-play.ROLLS_KEPT:]
            room["rolls"] = [x for x in rolls if "dice" not in x or x in done]
            self.save(db, room, key)
        return out

    def roll(self, rid, roll_id, tool=False, cancel=False):
        """Make a pending roll of the current turn, once. Only the character's owner rolls it; through a master
        tool only the host's own characters, and those nobody plays."""
        from . import remote_roleplay_play as play
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            rolls = room.get("rolls", [])
            at = next((i for i, x in enumerate(rolls) if (x["turn"], x["id"]) == (room["turn"], roll_id)), None)
            check(at is not None, "Esa tirada no existe en este turno.")
            found = rolls[at]
            if cancel:
                check(me == "gm" and "dice" not in found, "Una tirada hecha no se borra.")
                del rolls[at]
                self.save(db, room, key)
                return {"cancelled": roll_id}
            owner = room["owners"].get(found["character"])
            check(owner == me or (tool and me == "gm" and owner is None), "Esa tirada la hace su jugador.")
            if "dice" not in found:
                rolls[at] = found = play.roll(found)
                self.save(db, room, key)
        return found

    def start(self, rid):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm" and not room.get("started", True))
            check(room["sheets"], "Crea al menos un personaje antes de comenzar.")
            room.update(started=True, opening=True)
            self.save(db, room, key)

    def view(self, rid, master=False):
        from . import remote_roleplay_play as play
        with self.transaction(False) as db:
            room, _, me = self.load(db, rid)
        if master:
            check(me == "gm")
            return {k: room[k] for k in ("id", "title", "turn", "system", "sheets", "scene", "private")} | {
                "ready": ready(room), "actions": room["actions"] if ready(room) else {},
                "previous": room["history"][-1:], "started": room.get("started", True),
                "opening": room.get("opening", False), "images": room.get("images", []),
                "maps": [dict(map_id=m, name=name) for m, name in room.get("maps", {}).items()],
                "protocol_version": play.PROTOCOL_VERSION,
                "protocol": play.PROTOCOL + (play.VAMPIRE_PROTOCOL if play.vampire(room["system"]) else ""),
                "rules": room.get("rules", []), "frame": room.get("frame", {}),
                "rolls": [x for x in room.get("rolls", []) if x["turn"] >= room["turn"] - 1]}
        mine = [n for n, owner in room["owners"].items() if owner == me]
        return {k: room[k] for k in ("id", "title", "system", "turn", "scene")} | {
            "dice": room.get("dice", {}).get(me),
            # Whether the host still waits for a roll, without saying whose: some are private.
            "owed": me == "gm" and any("dice" not in x and x["turn"] == room["turn"] for x in room.get("rolls", [])),
            "gm": me == "gm", "mine": mine, "ready": ready(room), "chat": room.get("chat", []),
            "started": room.get("started", True), "opening": room.get("opening", False),
            "link": room.get("link") if me == "gm" else None, "about": room.get("about", {}),
            "avatars": {n: len(v) for n, v in room.get("avatars", {}).items()},
            "images": room.get("images", []), "maps": bool(room.get("maps")),
            "frame": room.get("frame", {}), "rules": room.get("rules", []),
            "rolls": [x for x in room.get("rolls", [])
                      if x["turn"] >= room["turn"] - 1 and (x["public"] or x["character"] in mine)],
            "players": {n: ("ready" if n in room["actions"] else "playing" if n in room["owners"] else "free")
                        for n in room["sheets"]},
            "sheets": {n: room["sheets"][n] for n in mine},
            "actions": {n: room["actions"][n] for n in mine if n in room["actions"]},
            "private": {n: room["private"][n] for n in mine if n in room["private"]},
            "history": [{"turn": h["turn"], "scene": h["scene"],
                         "private": {n: h["private"][n] for n in mine if n in h["private"]}}
                        for h in room["history"]]}

    def say(self, rid, text):
        """Table talk between the people at the table. It is not part of what the master tools return."""
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            mine = [n for n, owner in room["owners"].items() if owner == me]
            check(mine or me == "gm")
            line = dict(who=", ".join(mine) or "Anfitrión", text=words(text, 500), turn=room["turn"])
            room["chat"] = (room.get("chat", []) + [line])[-CHAT_KEPT:]
            self.save(db, room, key)

    def submit(self, rid, turn, name, action):
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(room["owners"].get(name) == me)
            check(playing(room), "La partida aún no ha empezado.")
            check(type(turn) is int and room["turn"] == turn and name not in room["actions"],
                  "Turno cambiado o acción ya confirmada.")
            room["actions"][name] = words(action, 3000)
            self.save(db, room, key)

    def resolve(self, rid, turn, scene, private=None, sheets=None, maps=None, frame=None, rules=None):
        from . import remote_roleplay_play as play
        with self.transaction(True) as db:
            room, key, me = self.load(db, rid)
            check(me == "gm")
            opening = room.get("opening", False)
            check(type(turn) is int and room["turn"] == turn and (opening or ready(room)),
                  "Turno incompleto o ya resuelto.")
            check(all("dice" in x for x in room.get("rolls", []) if x["turn"] == turn),
                  "Faltan tiradas por hacer (o cancela las pendientes).")
            shown = play.frame(frame)
            if rules is not None:
                room["rules"] = play.rules(rules)
            for values in (private, sheets):
                if values is not None:
                    check(isinstance(values, dict) and values.keys() <= room["sheets"].keys())
                    for value in values.values():
                        words(value, 5000)
            check(maps is None or (isinstance(maps, list) and len(maps) <= 20), "Cambios de mapa no válidos.")
            for change in maps or []:  # same transaction: a bad one leaves the turn unresolved
                check(isinstance(change, dict) and change.keys() <= {"map_id", "expected_version", "ops", "op_id"},
                      "Cambio de mapa no válido.")
                self.write_events(db, room, key, change.get("map_id"), change.get("ops"),
                                  change.get("expected_version"), change.get("op_id") or f"turn-{turn}")
            if not opening:  # the opening scene starts the first turn; it does not close one
                room["history"].append({k: room[k] for k in ("turn", "scene", "actions", "private")}
                                       | {"frame": room.get("frame", {})})
                turn += 1
            room["sheets"].update(sheets or {})
            room.update(turn=turn, scene=words(scene, 12000), actions={}, private=private or {}, opening=False,
                        frame=shown)
            self.save(db, room, key)
        return {"id": rid, "turn": turn}
