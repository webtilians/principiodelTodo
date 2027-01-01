"""A whole character at random, by the rules: fills in the same form a player would and leaves it for them to review.

The dice are the member's own (rules.throw): one already thrown stays, so asking again changes the choices, never
the rolls. No choice is made, kept or discarded because of what a die just gave."""
import secrets

from . import remote_roleplay_merp as merp, remote_roleplay_v20 as v20
from .remote_roleplay import Refused, check

TRIES = 300
NIGHT_NAMES = ("Adela", "Bruno", "Carla", "Damián", "Elvira", "Fabio", "Greta", "Héctor", "Inés", "Julián", "Katia",
               "Leandro", "Mireia", "Néstor", "Olga", "Pascual", "Renata", "Saúl", "Tamara", "Víctor")
NIGHT_SURNAMES = ("Alarcón", "Belmonte", "Cifuentes", "Duarte", "Escudero", "Ferrán", "Galván", "Herranz", "Ibarra",
                  "Ledesma", "Montalbán", "Navarrete", "Olmedo", "Quiroga", "Robledo", "Salvatierra", "Valcárcel")
CONCEPTS = ("periodista", "matón", "anticuaria", "médico forense", "detective", "músico callejero", "abogada",
            "contrabandista", "profesor de historia", "fotógrafa", "boxeador", "crupier", "taxista nocturno",
            "bibliotecaria", "informático", "actriz fracasada", "enterrador", "galerista", "exmilitar", "estafadora")
GEAR = ("móvil", "navaja", "coche", "linterna", "cámara de fotos", "ganzúas", "libreta", "gabardina", "moto",
        "encendedor", "portátil", "llaves de un almacén", "cuerda", "traje elegante")
FIRST = ("Ar", "Bel", "Cal", "Dor", "El", "Fen", "Gal", "Hal", "Ith", "Kar", "Lor", "Mar", "Nor", "Or", "Ran", "Tar", "Ul", "Var")
MIDDLE = ("a", "e", "i", "o", "ada", "eri", "imo", "ora", "una")
LAST = ("dan", "dir", "gar", "lin", "mar", "nor", "ric", "ros", "tan", "vel", "wen", "th")
USEFUL = ("Mochila", "Saco de dormir", "Pedernal y eslabón", "Cuerda (15 m)", "Antorchas (5)", "Odre",
          "Raciones de viaje (1 semana)", "Linterna", "Escudo", "Yelmo de cuero")


def vampire(held, rng, die):
    clan = rng.choice(list(v20.CLANS))
    form = dict(name=f"{rng.choice(NIGHT_NAMES)} {rng.choice(NIGHT_SURNAMES)}", clan=clan,
                nature=rng.choice(v20.ARCHETYPES), demeanor=rng.choice(v20.ARCHETYPES), concept=rng.choice(CONCEPTS),
                gear=", ".join(rng.sample(GEAR, 3)))
    for prefix, groups in (("pa", v20.ATTRIBUTES), ("ph", v20.ABILITIES)):
        for n, group in enumerate(rng.sample(list(groups), 3)):
            form[f"{prefix}{n}"] = group
    floors = {name: floor for _, names, _, _, floor, _ in v20.pools(form) for name in names}
    floors.update(humanity=0, willpower=0)
    while True:  # the budgets first and then the freebies: limits() opens them in that order
        top = v20.limits(form)
        free = [name for name, floor in floors.items() if top[name] > v20.placed(form, name, floor)]
        if not free:
            break
        name = rng.choice(free)
        form[name] = str(v20.placed(form, name, floors[name]) + 1)
    return form, v20.throw("blood", form, held, die)


def _background(rng, race):
    """One background option, its kind first so that the long lists do not crowd out the rest."""
    skill, second = rng.choice(merp.SKILLS), rng.choice(list(merp.SECONDARY))
    unknown = [name for name, who in merp.LANGUAGES.items() if who.get(race, 0) < 5]
    ability = rng.choice(list(merp.ABILITIES))
    ability += {"animal": "=" + rng.choice(merp.ANIMALS), "resistencia": "=" + rng.choice(merp.RR)}.get(ability, "")
    return rng.choice((f"hobby:{skill}", f"hobby2:{second}", f"stat2:{rng.choice(merp.STATS)}", "stat1",
                       f"lang:{rng.choice(unknown)}", f"skill5:{skill}", f"sec15:{second}", f"ability:{ability}",
                       f"item10:{skill}", f"item15:{skill}", f"adder:{rng.randint(1, 2)}", f"daily:{rng.randint(1, 4)}",
                       "money"))


def _merp_choices(held, rng):
    """Everything that is decided before the dice that depend on it; None when it does not fit what was thrown."""
    race, job = rng.choice(merp.RACES), rng.choice(list(merp.PROFESSIONS))
    i, (prime, realm, _), pool = merp.RACES.index(race), merp.PROFESSIONS[job], merp.POINTS[job]
    form = dict(name=rng.choice(FIRST) + rng.choice(MIDDLE) + rng.choice(LAST), race=race, job=job)
    if not realm:
        form["realm"] = realm = rng.choice(list(merp.OPEN_LISTS))

    # Stats: the best roll for the profession, except that elves owe Presence one of theirs.
    best = sorted(range(6), key=lambda n: -held["stats"][n])
    owed = {"Elfo noldo": 1, "Elfo sinda": 2, "Elfo silvano": 3}.get(race)
    slots = {}
    if owed:
        slots["PR"] = best.pop(0 if owed == 1 or prime == "PR" else 1)
    if prime not in slots:
        slots[prime] = best.pop(0)
    rest = [s for s in merp.STATS if s not in slots]
    slots.update(zip(rest, rng.sample(best, len(best))))
    form.update({"s_" + s: str(n) for s, n in slots.items()})
    if held["stats"][slots[prime]] < 90:
        form["prime90"] = "yes"

    # Background: what the dice already thrown commit to, and the rest free.
    born = merp.ADOLESCENCE["Desarrollo físico"][i]
    thrown, coins = len(held.get("tough", ())), len(held.get("coins", ()))
    body = {1: 1, 2: 1, 3: 2}[pool["cuerpo"]]
    taken = ["money"] * coins + ["hobby:Desarrollo físico"] * max(0, (thrown - born - body + 1) // 2)
    if len(taken) > merp.BACKGROUND[race]:
        return None
    if thrown:  # just the ranks of the dice thrown: one more each time would end up fitting nobody
        body -= max(0, min(body, born + 2 * (len(taken) - coins) + body - thrown))
    while len(taken) < merp.BACKGROUND[race]:
        option = _background(rng, race)
        if option not in taken and not (option == "money" and coins) and not (
                option == "hobby:Desarrollo físico" and thrown):
            taken.append(option)
    for n, option in enumerate(taken):
        form[f"bg{n}"] = option
        if option == "stat1":
            form.update({f"bg{n}_{k}": s for k, s in enumerate(rng.sample(merp.STATS, 3))})

    def give(names, points, room):
        """Spends a category's points: a first rank costs 1, and the second 2 more."""
        while points:
            open_ = [n for n in names if merp._count(form, n) < room(n) and merp._count(form, n) + 1 <= points]
            if not open_:
                return
            name = rng.choice(open_)
            points -= merp._count(form, name) + 1
            form[name] = str(merp._count(form, name) + 1)

    # Languages.
    known = {name: who.get(race, 0) for name, who in merp.LANGUAGES.items()}
    for _ in range(merp.LANGUAGE_RANKS[race]):
        name = rng.choice([n for n in known if known[n] < 5])
        known[name] += 1
        form["al_" + name] = str(merp._count(form, "al_" + name) + 1)
    give(["pl_" + n for n in known], pool["idiomas"], lambda key: min(2, 5 - known[key[3:]]))

    # Apprenticeship: each category's own points, and then whatever the transfers still allow.
    form["ap_Desarrollo físico"] = str(body)
    for category, skills in merp.CATEGORIES.items():
        if category not in ("movimiento", "cuerpo"):
            give(["ap_" + s for s in skills], pool[category], lambda key: 2)
    form["sp_points"] = str(held["spells"]["points"] if "spells" in held else pool["conjuros"])
    while True:
        top = merp.limits(form)
        free = [k for k in top if k.startswith(("ap_", "pl_")) and top[k] > merp._count(form, k)
                and k != "ap_Desarrollo físico"]
        if not free:
            break
        # Movement ranks cost one point each: its own points go first.
        moving = [k for k in free if k[3:] in merp.ARMOR_SKILLS]
        own = merp.development(form, job)[0]["movimiento"] < pool["movimiento"]
        name = rng.choice(moving if moving and own else free)
        form[name] = str(merp._count(form, name) + 1)

    # Spell lists: the one of adolescence was already thrown.
    lists = rng.sample(merp.OPEN_LISTS[realm] + merp.OWN_LISTS.get(job, ()), 4)
    points = merp._count(form, "sp_points")
    for key, on in (("sl_young", held["young"] <= merp.LIST_CHANCE[race]), ("sl_bg", "ability:conjuros" in taken),
                    ("sl_app", points > 0), ("sl_app2", points > 5)):
        if on:
            form[key] = lists.pop()

    # Outfit.
    open_ = merp.choices(form, held)
    if not open_["w1"] or not open_["armor"]:
        return None
    form["w1"], form["w2"] = rng.choice(open_["w1"]), rng.choice(open_["w2"])
    form["armor"] = rng.choice(open_["armor"])
    return form


def adventurer(held, rng, die):
    check("stats" in held, "Primero tira las características.")
    for group in ("appearance", "young"):
        held = merp.throw(group, {}, held, die)
    for _ in range(TRIES):
        form = _merp_choices(held, rng)
        if form is None:
            continue
        # Stand-in dice: whether the choices are legal is settled before the real ones are thrown.
        trial = held
        for group in _pending(form):
            trial = merp.throw(group, form, trial, lambda sides: 1)
        try:
            merp.build(form, trial)
        except Refused:
            continue
        for group in _pending(form):
            held = merp.throw(group, form, held, die)
        shop = list(merp.SHOP)
        for item in rng.sample(USEFUL, rng.randint(3, 6)):
            bought = dict(form, **{f"buy{shop.index(item)}": "yes"})
            try:
                merp.build(bought, held)
            except Refused:
                continue
            form = bought
        return form, held
    raise Refused("Con los dados que ya has tirado no sale una ficha al azar: termínala a mano.")


def _pending(form):
    return (["tough"] + (["spells"] if merp._count(form, "sp_points") else [])
            + (["coins"] if "money" in [form.get(f"bg{n}") for n in range(merp.SLOTS)] else []))


def fill(rules, held, rng=None, die=None):
    """(the form's fields, the member's dice) of a sheet that rules.build() accepts."""
    form, held = (vampire if rules is v20 else adventurer)(dict(held or {}), rng or secrets.SystemRandom(),
                                                           die or (lambda sides: secrets.randbelow(sides) + 1))
    rules.build(form, held)
    return form, held
