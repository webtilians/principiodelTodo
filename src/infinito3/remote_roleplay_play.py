"""Dice and the shape of a scene. The master says which modifiers apply and how to read a total; the server
only knows the two ways of rolling: a sum of dice, or Vampire's pool of d10 that counts successes."""
import re
import secrets

from .remote_roleplay import check, words

MERP = "MERP 2ª edición"
VAMPIRE = "Vampiro: La Mascarada V20"
SYSTEMS = (MERP, VAMPIRE)
ROLLS_KEPT = 200
OPEN = ("none", "high", "low", "both")
RULE_KINDS = ("official", "optional", "agreed", "ruling")
PROTOCOL_VERSION = 1
PROTOCOL = """Master protocol for INFINITO Roleplay, v1. Follow it whatever model you are.
1. Read the room (rp_get_context) before narrating. Sheets, rolls, maps and rules there override your memory.
2. Narrate from what the player's characters perceive. Companions and others have their own motives and may
   disagree. Do not favour the protagonist, and do not take an important decision for a player.
3. Players act freely. options are three to five suggestions, never a closed menu.
4. Ask for a roll only when the outcome is uncertain and matters. Use rp_roll_request with every modifier named
   and, when the rules give them, the bands. Never invent or restate a die result; never ask again for one
   already made. Players roll their own characters.
5. Resolve with rp_resolve_turn once the rolls are made: consequences in the scene, sheets and maps, and in
   frame the date and time, who speaks, suggestions, what everyone may see of health, and open objectives.
6. Time passes for everyone: others act meanwhile. Say the date and time in frame.clock.
7. What one character learns goes in private for that character until they tell the others.
8. Say whether a rule is official, optional, a choice of this table or your own ruling; never present an
   improvised one as official. Keep the table's choices in rules.
9. Record lasting changes (wounds, resources, money, items, relations, promises, quests) in the sheets."""
VAMPIRE_PROTOCOL = """
This table plays Vampire: The Masquerade, 20th anniversary edition (not V5, not the Dark Ages).
- Roll a pool with rp_roll_request: count is attribute + ability, difficulty (usually 6) is separate, modifiers
  add or remove dice. Set specialty when a speciality applies (each 10 counts twice) and willpower when the
  player spends a point. The server counts successes, ones cancel them and it marks the botch. Never use D100.
- Keep in each sheet the blood pool, willpower, humanity, health levels and disciplines, and update them.
- In frame.vitals use the health levels left out of 7."""


def vampire(system):
    return "vampir" in str(system).casefold()


def whole(value, low, high):
    check(type(value) is int and low <= value <= high, "Número fuera de rango.")
    return value


def bands(value):
    check(isinstance(value, list) and len(value) <= 12, "Rangos no válidos.")
    out = []
    for band in value:
        check(isinstance(band, dict) and band.keys() <= {"min", "max", "label"}, "Rango no válido.")
        clean = {key: whole(band[key], -9999, 9999) for key in ("min", "max") if key in band}
        out.append(dict(clean, label=words(band.get("label"), 120)))
    return out


def request(spec, characters):
    fields = {"id", "character", "label", "die", "count", "open", "modifiers", "bands", "natural", "public",
              "difficulty", "specialty", "willpower"}
    check(isinstance(spec, dict) and spec.keys() <= fields, "Tirada con campos desconocidos.")
    check(isinstance(spec.get("id"), str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", spec["id"]),
          "Identificador de tirada no válido.")
    who = spec.get("character", "")
    check(who == "" or who in characters, "Personaje desconocido.")
    modifiers = spec.get("modifiers", [])
    check(isinstance(modifiers, list) and len(modifiers) <= 12, "Modificadores no válidos.")
    pool = "difficulty" in spec
    check(pool or not {"specialty", "willpower"} & spec.keys(), "Especialidad y voluntad piden dificultad.")
    out = dict(id=spec["id"], character=who, label=words(spec.get("label"), 120),
               die=whole(spec.get("die", 10 if pool else 100), 2, 1000),
               count=whole(spec.get("count", 1), 1, 30 if pool else 10),
               open=spec.get("open", "none"), modifiers=[], bands=bands(spec.get("bands", [])),
               natural=bands(spec.get("natural", [])), public=spec.get("public", False))
    check(out["open"] in OPEN and type(out["public"]) is bool, "Tirada no válida.")
    check(out["open"] == "none" or (out["die"], out["count"]) == (100, 1), "Solo un D100 puede ser abierto.")
    if pool:
        out.update(difficulty=whole(spec["difficulty"], 2, 10), specialty=spec.get("specialty", False),
                   willpower=spec.get("willpower", False))
        check(out["die"] == 10 and out["open"] == "none" and not out["natural"]
              and type(out["specialty"]) is bool and type(out["willpower"]) is bool, "Reserva de dados no válida.")
    for item in modifiers:
        check(isinstance(item, dict) and item.keys() == {"label", "value"}, "Modificador no válido.")
        out["modifiers"].append(dict(label=words(item["label"], 60), value=whole(item["value"], -999, 999)))
    return out


def matching(rows, value):
    return next((b["label"] for b in rows if b.get("min", value) <= value <= b.get("max", value)), "")


def roll(spec, die=lambda sides: secrets.randbelow(sides) + 1):
    """The made roll. Open-ended: 96-100 rolls again and adds; 01-05 rolls again and subtracts (and that one,
    if 96-100, goes on subtracting). natural bands read the first die alone."""
    if "difficulty" in spec:
        return successes(spec, die)
    dice = [die(spec["die"]) for _ in range(spec["count"])]
    natural, first = sum(dice), dice[0]
    sign = 0
    if spec["open"] in ("high", "both") and first >= 96:
        sign = 1
    elif spec["open"] in ("low", "both") and first <= 5:
        sign = -1
    while sign and len(dice) < 20:
        extra = die(100)
        dice.append(extra)
        natural += sign * extra
        if extra < 96:
            break
    total = natural + sum(m["value"] for m in spec["modifiers"])
    outcome = matching(spec["natural"], first) or matching(spec["bands"], total)
    return dict(spec, dice=dice, natural_total=natural, total=total, outcome=outcome)


def successes(spec, die):
    """A V20 pool: each die reaching the difficulty is a success, each 1 takes one away, and a botch is no die
    reaching it with a 1 showing. Willpower adds a success nothing can cancel."""
    size = max(0, min(30, spec["count"] + sum(m["value"] for m in spec["modifiers"])))
    dice = [die(10) for _ in range(size)]
    good = [d for d in dice if d >= spec["difficulty"]]
    rolled = len(good) + (good.count(10) if spec["specialty"] else 0)
    total = max(0, rolled - dice.count(1)) + spec["willpower"]
    if total:
        outcome = matching(spec["bands"], total) or f"{total} {'éxito' if total == 1 else 'éxitos'}"
    else:
        outcome = "Pifia" if not good and 1 in dice else "Fallo"
    return dict(spec, dice=dice, natural_total=rolled, total=total, outcome=outcome)


def frame(value):
    """The parts of a scene everyone at the table sees."""
    if value is None:
        return {}
    keys = {"clock", "dialogue", "options", "vitals", "objectives"}
    check(isinstance(value, dict) and value.keys() <= keys, "Escena con campos desconocidos.")

    def rows(key, size):
        found = value.get(key, [])
        check(isinstance(found, list) and len(found) <= size, "Escena demasiado larga.")
        return found

    out = {}
    if value.get("clock"):
        out["clock"] = words(value["clock"], 80)
    said = []
    for row in rows("dialogue", 12):
        check(isinstance(row, dict) and row.keys() == {"who", "line"}, "Diálogo no válido.")
        said.append(dict(who=words(row["who"], 50), line=words(row["line"], 500)))
    vitals = []
    for row in rows("vitals", 12):
        check(isinstance(row, dict) and row.keys() <= {"name", "hp", "hp_max", "status"}, "Estado no válido.")
        clean = dict(name=words(row.get("name"), 50), hp=whole(row.get("hp"), -999, 9999),
                     hp_max=whole(row.get("hp_max"), 1, 9999))
        if row.get("status"):
            clean["status"] = words(row["status"], 80)
        vitals.append(clean)
    for key, found in (("dialogue", said), ("vitals", vitals),
                       ("options", [words(x, 120) for x in rows("options", 5)]),
                       ("objectives", [words(x, 120) for x in rows("objectives", 6)])):
        if found:
            out[key] = found
    return out


def rules(value):
    check(isinstance(value, list) and len(value) <= 30, "Reglas de mesa no válidas.")
    out = []
    for row in value:
        check(isinstance(row, dict) and row.keys() == {"kind", "text"} and row["kind"] in RULE_KINDS,
              "Regla no válida.")
        out.append(dict(kind=row["kind"], text=words(row["text"], 500)))
    return out
