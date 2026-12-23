"""Tactical Engine v1: a map is a list of events, its state is their fold, and what a person sees is that state
filtered by what the master declared their characters perceive. No game rules live here."""
import math
import re

from .remote_roleplay import Refused, check, words

PUBLIC = "*"
TYPES = ("zone", "wall", "door", "passage", "stairs", "water", "road", "forest", "obstacle", "trap", "object",
         "label", "entity")
KINDS = ("pc", "npc", "enemy", "creature", "object")
LINES = ("wall", "door", "passage", "water", "road")
EFFECTS = ("attack", "spell")
SPAN = 500
ITEMS_KEPT = 400
OPS_KEPT = 200
EVENTS_KEPT = 1000
FIELDS = {"id", "type", "x", "y", "w", "h", "points", "name", "zone", "hidden", "state", "note", "leads_to",
          "kind", "character", "hp", "hp_max", "show_hp", "status"}


def identifier(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value), "Identificador no válido.")
    return value


def number(value, low=0, high=SPAN):
    check(type(value) in (int, float) and math.isfinite(value) and low <= value <= high, "Número fuera de rango.")
    return round(value, 2) if value != int(value) else int(value)


def point(value):
    check(isinstance(value, (list, tuple)) and len(value) == 2, "Punto no válido.")
    return [number(value[0]), number(value[1])]


def clean_item(item):
    check(isinstance(item, dict) and item.keys() <= FIELDS, "Elemento con campos desconocidos.")
    out = dict(id=identifier(item.get("id")), type=item.get("type"))
    check(out["type"] in TYPES, "Tipo de elemento desconocido.")
    if "points" in item:
        check(out["type"] in LINES and isinstance(item["points"], list) and 2 <= len(item["points"]) <= 40,
              "Trazado no válido.")
        out["points"] = [point(p) for p in item["points"]]
    else:
        out.update(x=number(item.get("x")), y=number(item.get("y")),
                   w=number(item.get("w", 1), 0.1), h=number(item.get("h", 1), 0.1))
    for key, size in (("name", 60), ("state", 30), ("note", 600)):
        if item.get(key):
            out[key] = words(item[key], size)
    for key in ("zone", "leads_to"):
        if item.get(key):
            out[key] = identifier(item[key])
    for key in ("hidden", "show_hp"):
        if key in item:
            check(type(item[key]) is bool)
            out[key] = item[key]
    if out["type"] == "entity":
        out["kind"] = item.get("kind", "npc")
        check(out["kind"] in KINDS, "Clase de entidad desconocida.")
        if item.get("character"):
            out["character"] = words(item["character"], 50)
        for key in ("hp", "hp_max"):
            if item.get(key) is not None:
                out[key] = number(item[key], -999, 9999)
        if item.get("status"):
            check(isinstance(item["status"], list) and len(item["status"]) <= 8)
            out["status"] = [words(s, 30) for s in item["status"]]
    return out


def blank():
    return {"name": "", "width": 1, "height": 1, "unit": "m", "square": 1.5, "items": {}, "seen": {},
            "memory": {}, "moves": [], "effects": []}


def perceives(state, who, iid):
    item = state["items"].get(iid)
    if not item:
        return False
    if who != PUBLIC and item.get("character") == who:
        return True
    seen = state["seen"].get(iid, ())
    if PUBLIC in seen or who in seen:
        return True
    zone = item.get("zone")
    return bool(item["type"] != "entity" and not item.get("hidden") and zone and zone != iid
                and state["items"].get(zone, {}).get("type") == "zone" and perceives(state, who, zone))


def apply(state, ops, characters):
    """The next state. Refuses the whole batch on the first bad operation; the given state is not touched."""
    check(isinstance(ops, list) and 0 < len(ops) <= OPS_KEPT, "Lista de operaciones vacía o demasiado larga.")
    items, seen = dict(state["items"]), {k: set(v) for k, v in state["seen"].items()}
    out = dict(state, items=items, seen=seen, moves=[], effects=[])
    removed, forgotten = set(), []

    def known(iid):
        check(identifier(iid) in items, f"No existe «{iid}» en el mapa.")
        return iid

    def names(value):
        if value is None:
            return None
        check(isinstance(value, list) and value and set(value) <= set(characters), "Personaje desconocido.")
        return set(value)

    for op in ops:
        check(isinstance(op, dict), "Operación no válida.")
        kind = op.get("op")
        if kind == "map":
            for key, size in (("name", 80), ("unit", 8)):
                if key in op:
                    out[key] = words(op[key], size)
            for key in ("width", "height"):
                if key in op:
                    out[key] = number(op[key], 1)
            if "square" in op:
                out["square"] = number(op["square"], 0.01, 100000)
        elif kind == "add":
            item = clean_item(op.get("item"))
            check(item["id"] not in items, f"Ya existe «{item['id']}».")
            items[item["id"]] = item
            removed.discard(item["id"])
        elif kind == "change":
            iid = known(op.get("id"))
            changes = op.get("set")
            check(isinstance(changes, dict) and not {"id", "type"} & changes.keys(), "Cambio no válido.")
            merged = dict(items[iid], **changes)
            items[iid] = clean_item({k: v for k, v in merged.items() if v is not None})
        elif kind == "remove":
            iid = known(op.get("id"))
            removed.add(iid)
            del items[iid]
        elif kind == "move":
            iid = known(op.get("id"))
            item = items[iid]
            check("points" not in item, "Solo se mueven elementos con posición.")
            to = point(op.get("to"))
            path = op.get("path") or []
            check(isinstance(path, list) and len(path) <= 40, "Recorrido no válido.")
            out["moves"].append(dict(id=iid, path=[[item["x"], item["y"]], *map(point, path), to]))
            items[iid] = dict(item, x=to[0], y=to[1])
        elif kind in ("reveal", "conceal"):
            ids = op.get("ids")
            check(isinstance(ids, list) and ids, "Faltan los elementos.")
            who = names(op.get("to" if kind == "reveal" else "from"))
            for iid in map(known, ids):
                now = seen.get(iid, set())
                if kind == "reveal":
                    seen[iid] = now | (who or {PUBLIC})
                elif who is None:
                    seen[iid] = set()
                else:
                    seen[iid] = (set(characters) if PUBLIC in now else now) - who
                if kind == "conceal" and op.get("forget"):
                    forgotten.append((iid, who))
        elif kind == "effect":
            check(op.get("kind") in EFFECTS, "Efecto desconocido.")
            effect = dict(kind=op["kind"], source=known(op.get("from")))
            target = op.get("to")
            effect["target"] = known(target) if isinstance(target, str) else point(target)
            if op.get("label"):
                effect["label"] = words(op["label"], 60)
            out["effects"].append(effect)
        else:
            raise Refused("Operación de mapa desconocida.")
    check(len(items) <= ITEMS_KEPT, "Demasiados elementos en el mapa.")
    for item in items.values():
        ends = item.get("points") or [[item["x"], item["y"]]]
        check(all(x <= out["width"] and y <= out["height"] for x, y in ends), f"«{item['id']}» queda fuera del mapa.")

    # What each audience remembers: whatever it perceives now replaces what it knew.
    memory = {}
    for who in (PUBLIC, *characters):
        mine = dict(state["memory"].get(who, {}))
        for iid in removed:
            if perceives(state, who, iid):
                mine.pop(iid, None)
        for iid, only in forgotten:
            if only is None or who in only:
                mine.pop(iid, None)
        for iid, item in items.items():
            if perceives(out, who, iid):
                mine[iid] = item
        memory[who] = mine
    out["memory"] = memory
    out["before"] = {who: {m["id"] for m in out["moves"] if perceives(state, who, m["id"])} for who in memory}
    return out


def fold(events, characters):
    """Events carry the characters that existed when they were written, so history rebuilds the same way."""
    state = blank()
    for event in events:
        state = apply(state, event["ops"], sorted(set(event["characters"]) | set(characters)))
    return state


def view(state, characters=None, mine=()):
    """What to draw. characters=None is the master; otherwise the union of what those characters and the
    public have seen. A remembered item that is no longer perceived comes marked stale."""
    base = {k: state[k] for k in ("name", "width", "height", "unit", "square")}
    if characters is None:
        return dict(base, master=True, items=[dict(state["items"][i]) for i in sorted(state["items"])],
                    moves=state["moves"], effects=state["effects"])
    audiences = [PUBLIC, *sorted(characters)]
    found = {}
    for who in audiences:
        for iid, item in state["memory"].get(who, {}).items():
            current = perceives(state, who, iid)
            if iid not in found or current:
                found[iid] = (item, current)
    items = []
    for iid in sorted(found):
        item, current = found[iid]
        shown = {k: v for k, v in item.items() if k not in ("note", "hidden", "zone", "leads_to")}
        if item.get("character") not in mine and not item.get("show_hp"):
            shown.pop("hp", None)
            shown.pop("hp_max", None)
        if not current:
            shown["stale"] = True
            for key in ("hp", "hp_max", "status"):
                shown.pop(key, None)
        items.append(shown)
    now = {iid for iid, (_, current) in found.items() if current}
    before = set().union(*(state.get("before", {}).get(who, set()) for who in audiences))
    # Someone else's route may cross places these characters never saw: only its two seen ends are drawn.
    moves = [m if found[m["id"]][0].get("character") in mine else dict(m, path=[m["path"][0], m["path"][-1]])
             for m in state["moves"] if m["id"] in now and m["id"] in before]
    effects = [e for e in state["effects"]
               if e["source"] in now and (not isinstance(e["target"], str) or e["target"] in now)]
    return dict(base, master=False, items=items, moves=moves, effects=effects)


def centre(item):
    if "points" in item:
        xs, ys = zip(*item["points"])
        return (sum(xs) / len(xs), sum(ys) / len(ys))
    return (item["x"] + item["w"] / 2, item["y"] + item["h"] / 2)


def crosses(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def measure(state, first, second):
    """Advice for the master: the distance, and which walls or shut doors cross the straight line."""
    items = state["items"]
    check(first in items and second in items, "No existe ese elemento en el mapa.")
    a, b = centre(items[first]), centre(items[second])
    blocked = []
    for iid in sorted(items):
        item = items[iid]
        if item["type"] != "wall" and not (item["type"] == "door" and item.get("state") != "open"):
            continue
        if "points" in item:
            sides = list(zip(item["points"], item["points"][1:]))
        else:
            x, y, w, h = item["x"], item["y"], item["w"], item["h"]
            corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            sides = list(zip(corners, corners[1:] + corners[:1]))
        if iid not in (first, second) and any(crosses(a, b, c, d) for c, d in sides):
            blocked.append(iid)
    return dict(distance=round(math.dist(a, b) * state["square"], 1), unit=state["unit"], blocked_by=blocked)
