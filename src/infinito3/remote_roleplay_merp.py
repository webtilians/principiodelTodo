"""Character creation of Middle-earth Role Playing (ICE, 1986 edition), section 3 and tables BT-1..6,
CGT-2..5, ST-1 and ST-4 of the rulebook. The server rolls every die and checks every choice."""
import secrets

from .remote_roleplay import check, words

STATS = ("FU", "AG", "CO", "IG", "IT", "PR")
STAT_NAMES = dict(zip(STATS, ("Fuerza", "Agilidad", "Constitución", "Inteligencia", "Intuición", "Presencia")))

# CGT-5 columns, then BT-3 (stat modifiers, resistance modifiers: essence, channeling, poison, disease).
RACES = ("Enano", "Umli", "Elfo noldo", "Elfo sinda", "Elfo silvano", "Medio elfo", "Hobbit", "Beórnida",
         "Númenóreano negro", "Corsario", "Dorwinion", "Dúnadan", "Dunlendino", "Oriental", "Haradrim", "Lossoth",
         "Rohir", "Hombre rural", "Hombre urbano", "Variag", "Hombre de los bosques", "Wose")
_MAN = ((5, 0, 0, 0, 0, 0), (0, 0, 0, 0))
MODS = dict.fromkeys(RACES, _MAN)
MODS.update({
    "Enano": ((5, -5, 15, 0, -5, -5), (40, 0, 10, 10)), "Umli": ((5, 0, 10, 0, -5, -5), (20, 0, 5, 5)),
    "Elfo noldo": ((0, 15, 10, 5, 5, 15), (0, 0, 10, 100)), "Elfo sinda": ((0, 10, 5, 0, 5, 10), (0, 0, 10, 100)),
    "Elfo silvano": ((0, 10, 0, 0, 5, 5), (0, 0, 10, 100)), "Medio elfo": ((5, 5, 5, 0, 0, 5), (0, 0, 5, 50)),
    "Hobbit": ((-20, 15, 15, 0, -5, -5), (50, 20, 30, 15)), "Dúnadan": ((5, 0, 10, 0, 0, 5), (0, 0, 5, 5)),
    "Wose": ((0, 0, 5, 0, 0, -5), (20, 0, 0, 0))})

ARMOR_SKILLS = ("Sin armadura", "Cuero blando", "Cuero rígido", "Cota de malla", "Coraza")
ARMOR_CAP = (2, 3, 5, 7, 9)
ARMOR_PENALTY = (0, -15, -30, -45, -60)
WEAPON_SKILLS = ("Filo 1 mano", "Contundente 1 mano", "Dos manos", "Arrojadizas", "Proyectiles", "Asta")
GENERAL = ("Trepar", "Montar", "Nadar", "Rastrear")
SUBTERFUGE = ("Emboscar", "Acechar/Esconderse", "Abrir cerraduras", "Desarmar trampas")
MAGICAL = ("Leer runas", "Usar objetos", "Conjuros dirigidos")
SKILLS = ARMOR_SKILLS + WEAPON_SKILLS + GENERAL + SUBTERFUGE + MAGICAL + ("Desarrollo físico", "Percepción")
CATEGORIES = dict(movimiento=ARMOR_SKILLS, armas=WEAPON_SKILLS, generales=GENERAL, subterfugio=SUBTERFUGE,
                  magia=MAGICAL, cuerpo=("Desarrollo físico",))
CATEGORY_NAMES = dict(movimiento="Movimiento y maniobra", armas="Armas", generales="Generales",
                      subterfugio="Subterfugio", magia="Magia", cuerpo="Desarrollo físico", idiomas="Idiomas",
                      conjuros="Listas de conjuros")
# BT-2: the stat of each skill. Ambush has none.
SKILL_STAT = dict(zip(SKILLS, ("AG", "AG", "AG", "FU", "FU", "FU", "FU", "FU", "AG", "AG", "FU", "AG", "IT", "AG",
                              "IG", None, "PR", "IG", "IT", "IG", "IT", "AG", "CO", "IT")))

# CGT-5: one string per skill, one figure per race in RACES order.
_CGT5 = {
    "Sin armadura": "1111111111111111111111", "Cuero blando": "0300000000000001301013",
    "Cuero rígido": "1300010002111000110000", "Cota de malla": "3000010020020000210000",
    "Filo 1 mano": "0011110 0120 2 0 110211212", "Contundente 1 mano": "4300000000101000000000",
    "Dos manos": "0100000100010000000000", "Arrojadizas": "1100002111102113010114",
    "Proyectiles": "0012322 0111 1 1 200111110", "Asta": "0000000200112222110111",
    "Trepar": "1001212200005000000033", "Montar": "0011110010 2 1 0570 8 10400",
    "Nadar": "0122310235111002111012", "Emboscar": "0000000000000000000002",
    "Acechar/Esconderse": "0123425400002004010144", "Abrir cerraduras": "1000001000000000000000",
    "Desarmar trampas": "1000001000000000000000", "Leer runas": "0021110010010000001000",
    "Usar objetos": "0011000010010000001000", "Desarrollo físico": "3211112322133223221223",
    "Percepción": "2133314100001111111111"}
ADOLESCENCE = {skill: tuple(int(c) for c in row.replace(" ", "")) for skill, row in _CGT5.items()}
LIST_CHANCE = dict(zip(RACES, (3, 5, 40, 30, 20, 10, 0, 3, 10, 5, 10, 10, 2, 2, 2, 5, 3, 3, 15, 5, 3, 5)))
LANGUAGE_RANKS = dict(zip(RACES, (4, 3, 10, 8, 6, 4, 3, 3, 6, 5, 5, 6, 2, 2, 3, 1, 4, 4, 5, 3, 2, 2)))
BACKGROUND = dict(zip(RACES, (4, 4, 2, 3, 4, 3, 5, 5, 3, 5, 5, 3, 4, 4, 5, 4, 5, 5, 5, 4, 5, 5)))


def _speakers(text):
    return {race: int(rank) for race, rank in (part.rsplit(" ", 1) for part in text.split(", "))}


# ST-1: the rank each race starts with. For the Haradrim, the northern figures.
LANGUAGES = {
    "Adunaico": _speakers("Númenóreano negro 5, Corsario 5, Dúnadan 4, Elfo noldo 3"),
    "Apysaico": _speakers("Haradrim 4"), "Atliduk": _speakers("Beórnida 5"),
    "Lengua negra": {}, "Dunael": _speakers("Dunlendino 5, Rohir 1, Wose 2"),
    "Haradaico": _speakers("Númenóreano negro 5, Corsario 4, Haradrim 5, Variag 3"),
    "Khuzdul": _speakers("Enano 5, Umli 1"), "Kuduk": _speakers("Hobbit 5"),
    "Labba": _speakers("Lossoth 5, Umli 2"), "Logathig": _speakers("Dorwinion 5, Oriental 5"),
    "Nahaiduk": _speakers("Beórnida 5, Hombre de los bosques 5"), "Orco": {}, "Pukael": _speakers("Wose 5"),
    "Quenya": _speakers("Dúnadan 1, Medio elfo 3, Elfo noldo 5, Elfo silvano 2, Elfo sinda 3"),
    "Rohirric": _speakers("Rohir 5"),
    "Sindarin": _speakers("Dúnadan 4, Enano 3, Medio elfo 5, Lossoth 2, Hombre de los bosques 2, Elfo noldo 5, "
                          "Elfo silvano 5, Elfo sinda 5"),
    "Silvano": _speakers("Elfo silvano 5, Elfo sinda 4"), "Umitico": _speakers("Umli 5"),
    "Varadja": _speakers("Variag 5"), "Waildyth": _speakers("Beórnida 5"),
    "Oestron": _speakers("Beórnida 5, Númenóreano negro 5, Corsario 5, Dorwinion 5, Dúnadan 5, Dunlendino 4, "
                         "Enano 5, Oriental 2, Medio elfo 5, Hobbit 5, Lossoth 2, Elfo noldo 5, Haradrim 5, Rohir 5, "
                         "Hombre rural 5, Elfo silvano 4, Elfo sinda 5, Hombre urbano 5, Umli 2, Variag 2, "
                         "Hombre de los bosques 2, Wose 2")}

# 2.4 and BT-6: prime stat, realm ("" = the player chooses) and bonus per level.
PROFESSIONS = {
    "Guerrero": ("FU", "", {**dict.fromkeys(WEAPON_SKILLS, 3), **dict.fromkeys(GENERAL, 1), "Desarrollo físico": 2}),
    "Explorador": ("AG", "", {**dict.fromkeys(WEAPON_SKILLS + GENERAL, 1), **dict.fromkeys(SUBTERFUGE[1:], 2),
                              "Percepción": 3}),
    "Mago": ("IG", "Esencia", {"Leer runas": 2, "Usar objetos": 2, "Conjuros base": 2, "Conjuros dirigidos": 3}),
    "Animista": ("IT", "Canalización", {**dict.fromkeys(GENERAL, 1), "Leer runas": 1, "Usar objetos": 1,
                                        "Percepción": 1, "Conjuros dirigidos": 2, "Conjuros base": 2}),
    "Montaraz": ("CO", "Canalización", {**dict.fromkeys(WEAPON_SKILLS, 2), **dict.fromkeys(GENERAL, 3),
                                        "Percepción": 2, "Acechar/Esconderse": 2}),
    "Bardo": ("PR", "Esencia", {**dict.fromkeys(WEAPON_SKILLS + GENERAL + SUBTERFUGE[1:] + MAGICAL, 1),
                                "Conjuros base": 1, "Percepción": 1})}
# CGT-4, in the order of CATEGORY_NAMES.
POINTS = {prof: dict(zip(CATEGORY_NAMES, row)) for prof, row in dict(
    Guerrero=(3, 5, 2, 2, 0, 3, 0, 0), Mago=(0, 0, 2, 0, 5, 1, 2, 5), Animista=(1, 1, 2, 1, 2, 1, 2, 5),
    Explorador=(1, 3, 3, 5, 0, 2, 1, 0), Montaraz=(2, 3, 4, 2, 0, 2, 1, 1), Bardo=(0, 2, 2, 2, 3, 1, 3, 2)).items()}

OPEN_LISTS = {
    "Esencia": ("Physical Enhancement", "Essence Hand", "Unbarring Ways", "Illusions", "Spell Ways",
                "Essence's Ways", "Spirit Mastery", "Essence Perceptions"),
    "Canalización": ("Detection Mastery", "Sound/Light Ways", "Calm Spirits", "Surface Ways", "Protections",
                     "Spell Defense", "Nature's Movement", "Nature's Lore")}
OWN_LISTS = {
    "Mago": ("Earth Law", "Ice Law", "Light Law", "Fire Law", "Lofty Bridge", "Water Law", "Living Change",
             "Wind Law"),
    "Bardo": ("Controlling Songs", "Item Lore", "Lore", "Sound Control"),
    "Montaraz": ("Path Mastery", "Moving Ways", "Nature's Guises", "Nature's Ways"),
    "Animista": ("Plant Mastery", "Direct Channeling", "Animal Mastery", "Bone/Muscle Ways", "Blood Ways",
                 "Organ Ways", "Purifications", "Creations")}
SECONDARY = dict(Acrobacia="AG", Actuar="PR", Espeleología="IG", Contorsionismo="AG", Cocina="IT", Danza="IG",
                 Buceo="AG", Flechería="AG", Forrajeo="IT", Juego="IT", Pastoreo="PR", Peletería="AG",
                 Meditación="PR", Música="AG", Oratoria="PR", Cuerdas="IG", Remo="FU", Navegación="IT",
                 Señales="IG", Esquí="AG", Herrería="FU", Astronomía="IT", Trampas="IG", Prestidigitación="PR",
                 Volteretas="AG", Meteorología="IT", Talla="AG")

# ST-4. Prices in tin pieces (1 gp = 10 sp = 100 bp = 1000 cp = 10000 tp).
WEAPONS = {name: skill for skill, names in {
    "Filo 1 mano": "Espada ancha,Daga,Hacha de mano,Cimitarra,Espada corta,Látigo",
    "Contundente 1 mano": "Clava,Maza,Mangual de puntas,Red,Martillo de guerra",
    "Dos manos": "Hacha de batalla,Mayal,Bastón,Mandoble", "Asta": "Alabarda,Jabalina,Lanza de caballería,Lanza",
    "Proyectiles": "Boleadoras,Arco compuesto,Ballesta,Arco largo,Arco corto,Honda"}.items()
    for name in names.split(",")}
THROWN = ("Daga", "Hacha de mano", "Jabalina", "Lanza")
ARMORS = ("Ninguna", "Cuero blando", "Cuero rígido", "Cota de malla", "Coraza")
SHOP = {"Escudo": 5500, "Yelmo de cuero": 2500, "Yelmo de metal": 4000, "Brazales de cuero": 2000,
        "Grebas de cuero": 2000, "Brazales de metal": 4000, "Grebas de metal": 4000, "Mochila": 200,
        "Saco de dormir": 200, "Pedernal y eslabón": 100, "Cuerda (15 m)": 400, "Cuerda superior (15 m)": 1200,
        "Linterna": 1200, "Frasco de aceite": 300, "Juego de ganzúas": 1000, "Lona": 100, "Tienda": 2000,
        "Antorchas (5)": 15, "Odre": 10, "Raciones de viaje (1 semana)": 100, "20 flechas": 400,
        "20 virotes": 1100, "Carcaj": 100}
# CGT-2 money option: (highest roll, gold pieces).
MONEY = ((2, 1), (5, 2), (15, 5), (25, 10), (35, 15), (45, 20), (55, 30), (65, 35), (70, 40), (75, 50), (80, 60),
         (85, 70), (90, 80), (94, 100), (97, 125), (99, 150), (100, 200))
ABILITIES = {"animal": "Empatía con un animal (+25)", "infravision": "Infravisión (30 m)",
             "resistencia": "Resistencia (+10 a una TR)", "conjuros": "Lista de conjuros adicional",
             "movimiento": "Ágil (+10 a maniobras en movimiento)", "observador": "Muy observador (+10 percibir y rastrear)",
             "reflejos": "Reflejos (+5 BD y +5 BO)", "carisma": "Carismático (+10 liderazgo)",
             "dolor": "Resistente al dolor (+3 por dado de vida)"}
ANIMALS = ("Halcón", "Comadreja", "Gato", "Perro", "Caballo")
RR = ("Esencia", "Canalización", "Veneno", "Enfermedad")
SLOTS = max(BACKGROUND.values())


def stat_bonus(value):
    """BT-1."""
    for low, bonus in ((102, 35), (101, 30), (100, 25), (98, 20), (95, 15), (90, 10), (75, 5), (25, 0), (10, -5),
                       (5, -10), (3, -15), (2, -20)):
        if value >= low:
            return bonus
    return -25


def power_points(value):
    return next((pp for low, pp in ((102, 4), (100, 3), (95, 2), (75, 1)) if value >= low), 0)


def rank_bonus(ranks):
    """BT-4."""
    if not ranks:
        return -25
    return 5 * min(ranks, 10) + 2 * max(0, min(ranks, 20) - 10) + max(0, ranks - 20)


DICE = ("stats", "appearance", "young", "spells", "tough", "coins")


def _d(sides):
    return secrets.randbelow(sides) + 1


def body_ranks(form):
    """Ranks in body development with the choices made so far: one die each."""
    race = str(form.get("race", ""))
    if race not in RACES:
        return 0
    ranks = ADOLESCENCE["Desarrollo físico"][RACES.index(race)]
    ranks += 2 * sum(form.get(f"bg{n}") == "hobby:Desarrollo físico" for n in range(SLOTS))
    return ranks + min(_count(form, "ap_Desarrollo físico"), 2)


def throw(group, form, held, die=_d):
    """The dice this member holds after throwing one group. A die already thrown is never thrown again; what
    depends on a choice (points in spell lists, ranks, money options) commits the player to it."""
    held = dict(held)
    if group == "stats" and group not in held:
        stats = []
        while len(stats) < 6:
            value = die(100)
            if value >= 20:
                stats.append(value)
        held[group] = stats
    elif group in ("appearance", "young") and group not in held:
        held[group] = die(100)
    elif group == "spells" and group not in held:
        points = min(_count(form, "sp_points"), 10)
        check(points, "Pon primero los puntos de desarrollo en listas de conjuros.")
        held[group] = dict(points=points, dice=[die(100) for _ in range((points + 4) // 5)])
    elif group == "tough":
        need = body_ranks(form)
        check(need, "No tienes rangos de desarrollo físico que tirar.")
        found = held.get(group, [])
        held[group] = found + [die(10) for _ in range(need - len(found))]
    elif group == "coins":
        need = sum(form.get(f"bg{n}") == "money" for n in range(SLOTS))
        found = held.get(group, [])
        check(need, "Elige primero «Tirada de dinero» en una opción de trasfondo.")
        held[group] = found + [die(100) for _ in range(need - len(found))]
    return held


def number(form, key, high):
    value = str(form.get(key, "") or "0").strip()
    check(value.isdecimal() and len(value) <= 3 and int(value) <= high, f"Valor no válido en «{key}».")
    return int(value)


def pick(form, key, options, what):
    value = str(form.get(key, ""))
    check(value in options, f"Elige {what}.")
    return value


def build(form, rolls):
    """The sheet of the form's choices over these dice, or Refused naming the first rule they break."""
    check(rolls and "stats" in rolls, "Primero tira las características.")
    race = pick(form, "race", RACES, "una raza")
    job = pick(form, "job", PROFESSIONS, "una profesión")
    prime, realm, per_level = PROFESSIONS[job]
    realm = realm or pick(form, "realm", OPEN_LISTS, "el reino de magia")

    # Stats: each of the six rolls goes to one stat.
    slots = [str(form.get("s_" + s, "")) for s in STATS]
    check(sorted(slots) == list("012345"), "Asigna cada una de las seis tiradas a una característica distinta.")
    values = {s: rolls["stats"][int(i)] for s, i in zip(STATS, slots)}
    allowed = {"Elfo noldo": 1, "Elfo sinda": 2, "Elfo silvano": 3}.get(race)
    if allowed:
        check(values["PR"] >= sorted(rolls["stats"], reverse=True)[allowed - 1],
              f"Un {race.lower()} debe poner en Presencia una de sus {allowed} mejores tiradas."
              if allowed > 1 else "Un elfo noldo debe poner en Presencia su mejor tirada.")
    if form.get("prime90") == "yes":
        values[prime] = 90

    # Background options (3.5 and CGT-2).
    ranks = {skill: (ADOLESCENCE[skill][RACES.index(race)] if skill in ADOLESCENCE else 0) for skill in SKILLS}
    special, secondary, extras, lists, spoken_bg = {}, {}, [], [], []
    money, resist, sec_bonus, coins = 2, {}, {}, 0

    def add(skill, amount):
        special[skill] = special.get(skill, 0) + amount

    taken = 0
    for i in range(SLOTS):
        choice = str(form.get(f"bg{i}", ""))
        if not choice:
            continue
        taken += 1
        kind, _, arg = choice.partition(":")
        if kind == "hobby":
            check(arg in SKILLS, "Habilidad de afición no válida.")
            ranks[arg] += 2
        elif kind == "hobby2":
            check(arg in SECONDARY, "Habilidad secundaria no válida.")
            secondary[arg] = secondary.get(arg, 0) + 5
        elif kind == "stat2":
            check(arg in STATS)
            values[arg] += 2
        elif kind == "stat1":
            three = [str(form.get(f"bg{i}_{n}", "")) for n in range(3)]
            check(len(set(three)) == 3 and set(three) <= set(STATS), "Elige tres características distintas para +1.")
            for s in three:
                values[s] += 1
        elif kind == "lang":
            check(arg in LANGUAGES, "Idioma no válido.")
            spoken_bg.append(arg)
        elif kind == "skill5":
            check(arg in SKILLS, "Habilidad no válida.")
            add(arg, 5)
        elif kind == "sec15":
            check(arg in SECONDARY, "Habilidad secundaria no válida.")
            sec_bonus[arg] = sec_bonus.get(arg, 0) + 15
        elif kind == "ability":
            check(arg.split("=")[0] in ABILITIES, "Habilidad especial no válida.")
            name, _, detail = arg.partition("=")
            if name == "animal":
                check(detail in ANIMALS, "Elige el animal.")
                extras.append(f"Empatía con {detail.lower()} y compañero animal (+25 en maniobras con él)")
            elif name == "resistencia":
                check(detail in RR, "Elige contra qué es la resistencia.")
                resist[detail] = resist.get(detail, 0) + 10
            else:
                check(not detail)
                check(name != "conjuros" or "Lista de conjuros adicional" not in extras, "Solo una lista adicional.")
                extras.append(ABILITIES[name])
        elif kind in ("item10", "item15"):
            check(arg in SKILLS, "Objeto no válido.")
            add(arg, int(kind[4:]))
            extras.append(f"Objeto mágico +{kind[4:]} ({arg})")
        elif kind == "adder":
            check(arg in ("1", "2"), "Objeto no válido.")
            extras.append(f"Objeto mágico: +{arg} conjuros al día")
        elif kind == "daily":
            check(arg in ("1", "2", "3", "4"), "Objeto no válido.")
            extras.append(f"Objeto con un conjuro de nivel {arg}, {5 - int(arg)} al día (el máster elige cuál)")
        elif kind == "money":
            coins += 1
        else:
            check(False, "Opción de trasfondo no válida.")
    check(taken == BACKGROUND[race], f"Elige exactamente {BACKGROUND[race]} opciones de trasfondo ({taken} elegidas).")
    check(all(v <= 101 for v in values.values()), "Ninguna característica puede pasar de 101.")

    # Adolescence languages.
    spoken = {name: who.get(race, 0) for name, who in LANGUAGES.items()}
    extra_ranks = 0
    for name in LANGUAGES:
        amount = number(form, "al_" + name, 5)
        spoken[name] += amount
        extra_ranks += amount
    check(extra_ranks == LANGUAGE_RANKS[race],
          f"Reparte exactamente {LANGUAGE_RANKS[race]} rangos de idioma de adolescencia ({extra_ranks} puestos).")
    check(all(v <= 5 for v in spoken.values()), "Ningún idioma pasa de rango 5.")

    # Apprenticeship (3.6): development points by category, with transfers.
    for category, skills in CATEGORIES.items():
        for skill in skills:
            added = number(form, "ap_" + skill, 9 if category == "movimiento" else 2)
            ranks[skill] += added
    for name in LANGUAGES:
        added = number(form, "pl_" + name, 2)
        spoken[name] += added
    check(all(v <= 5 for v in spoken.values()), "Ningún idioma pasa de rango 5.")
    for name in spoken_bg:
        spoken[name] = 5
    seen = number(form, "ap_Percepción", 2)
    ranks["Percepción"] += seen
    list_points = number(form, "sp_points", 40)
    _, needed, spare = development(form, job)
    check(needed <= spare, f"No llegan los puntos de desarrollo: hacen falta {needed} sobrantes y hay {spare}.")
    for skill, cap in zip(ARMOR_SKILLS, ARMOR_CAP):
        check(ranks[skill] <= cap, f"{skill}: como mucho {cap} rangos.")

    # Spell lists.
    allowed_lists = OPEN_LISTS[realm] + OWN_LISTS.get(job, ())

    def learn(key, why):
        name = pick(form, key, allowed_lists, f"una lista de conjuros ({why})")
        check(name not in lists, "No puedes aprender dos veces la misma lista.")
        lists.append(name)

    check("appearance" in rolls, "Falta tirar la apariencia.")
    if LIST_CHANCE[race]:
        check("young" in rolls, "Falta tirar la lista de conjuros de adolescencia.")
        if rolls["young"] <= LIST_CHANCE[race]:
            learn("sl_young", "la tirada de adolescencia salió bien")
    if "Lista de conjuros adicional" in extras:
        learn("sl_bg", "trasfondo")
    pending = []
    spells = rolls.get("spells")
    check(not spells or spells["points"] == list_points,
          f"Ya tiraste las listas con {spells['points'] if spells else 0} puntos: deja esos.")
    check(spells or not list_points, "Falta tirar las listas de conjuros en las que gastas puntos.")
    left, die_at = list_points, 0
    for key in ("sl_app", "sl_app2"):
        if not left:
            break
        name = pick(form, key, allowed_lists, "la lista en la que gastas puntos")
        check(name not in lists and die_at < 2, "Elige otra lista.")
        chance = min(left, 5) * 20
        if spells["dice"][die_at] <= chance:
            lists.append(name)
        else:
            pending.append(f"{name} {chance}%")
        left, die_at = max(0, left - 5), die_at + 1
    check(not left, "No se pueden poner puntos en más de dos listas.")

    # Outfit (3.7).
    armor = pick(form, "armor", ARMORS, "una armadura")
    bonus = {s: stat_bonus(values[s]) + MODS[race][0][STATS.index(s)] for s in STATS}
    moving = [rank_bonus(ranks[skill]) + bonus[SKILL_STAT[skill]] + ARMOR_PENALTY[i] for i, skill in enumerate(ARMOR_SKILLS)]
    check(moving[ARMORS.index(armor)] >= -10,
          f"No puedes empezar con {armor.lower()}: tu bono de maniobra con ella es {moving[ARMORS.index(armor)]:+d} "
          "(hace falta -10 o más).")
    weapons = [pick(form, k, WEAPONS, "dos armas") for k in ("w1", "w2")]
    for weapon in weapons:
        check(ranks[WEAPONS[weapon]] or (weapon in THROWN and ranks["Arrojadizas"]),
              f"Necesitas al menos un rango en {WEAPONS[weapon].lower()} para empezar con: {weapon.lower()}.")
    bought = [item for n, item in enumerate(SHOP) if form.get(f"buy{n}") == "yes"]
    thrown = rolls.get("coins", [])
    check(len(thrown) <= coins, f"Ya has tirado {len(thrown)} veces por dinero: elige esa opción {len(thrown)} veces.")
    check(len(thrown) == coins, "Falta tirar el dinero de trasfondo.")
    for value in thrown:
        gold = next(g for high, g in MONEY if value <= high)
        money += gold
        extras.append(f"Dinero de trasfondo: {gold} monedas de oro")
    cash = money * 10000 - sum(SHOP[item] for item in bought)
    check(cash >= 0, "No te llega el dinero para esas compras.")

    # Totals (3.73). Level 1.
    helm = any(item.startswith("Yelmo") for item in bought)

    def total(skill):
        stat = SKILL_STAT[skill]
        out = rank_bonus(ranks[skill]) + (bonus[stat] if stat else 0)
        if skill != "Emboscar":
            out += per_level.get(skill, 0)
        out += special.get(skill, 0)
        if skill in ARMOR_SKILLS:
            out += ARMOR_PENALTY[ARMOR_SKILLS.index(skill)]
            out += 10 if ABILITIES["movimiento"] in extras else 0
            out -= 5 if "Grebas" in " ".join(bought) else 0
            out = min(out, bonus["AG"] + 10)
        if skill in WEAPON_SKILLS:
            out += 5 if ABILITIES["reflejos"] in extras else 0
            out -= 5 if "Brazales" in " ".join(bought) else 0
        if skill in ("Percepción", "Rastrear") and ABILITIES["observador"] in extras:
            out += 10
        if skill == "Percepción" and helm:
            out -= 5
        return out

    dice = ranks["Desarrollo físico"]
    tough = 3 if ABILITIES["dolor"] in extras else 0
    found = rolls.get("tough", [])
    check(len(found) <= dice, f"Ya has tirado {len(found)} dados de desarrollo físico: no puedes bajar de {len(found)} rangos.")
    check(len(found) == dice, f"Falta tirar el desarrollo físico ({dice} dados).")
    hits = (sum(found) + tough * dice + 5 + bonus["CO"] + per_level.get("Desarrollo físico", 0)
            + special.get("Desarrollo físico", 0))
    power = power_points(values["IG" if realm == "Esencia" else "IT"])
    defence = bonus["AG"] + (5 if ABILITIES["reflejos"] in extras else 0)
    lead = bonus["PR"] + (10 if ABILITIES["carisma"] in extras else 0)
    race_rr = MODS[race][1]
    saves = [f"{name} {bonus[stat] + race_rr[n] + resist.get(name, 0):+d}"
             for n, (name, stat) in enumerate(zip(RR, ("IG", "IT", "CO", "CO")))]
    appearance = max(1, min(100, rolls["appearance"] + stat_bonus(values["PR"])))

    lines = [f"{race} · {job}, nivel 1 (10000 PX) · Reino: {realm}",
             ", ".join(f"{s} {values[s]}/{bonus[s]:+d}" for s in STATS) + f", AP {appearance}",
             f"PV {hits}, PP {power}, BD {defence:+d}" + (", escudo: +25 a la BD" if "Escudo" in bought else ""),
             "Bonos de habilidad: " + "; ".join(
                 f"{skill} {total(skill):+d} ({ranks[skill]} rg)" for skill in SKILLS
                 if skill != "Desarrollo físico"),
             f"Bonos especiales: Liderazgo e influencia {lead:+d}; Conjuros base {per_level.get('Conjuros base', 0):+d}",
             "Bonos de resistencia: " + "; ".join(saves)]
    if secondary or sec_bonus:
        lines.append("Habilidades secundarias: " + "; ".join(
            f"{name} {rank_bonus(secondary.get(name, 0)) + bonus[SECONDARY[name]] + sec_bonus.get(name, 0):+d} "
            f"({secondary.get(name, 0)} rg)" for name in SECONDARY if name in secondary or name in sec_bonus))
    lines.append("Idiomas: " + "; ".join(f"{name} {rank}" for name, rank in spoken.items() if rank))
    if lists:
        lines.append("Habilidades de conjuros (listas aprendidas): " + "; ".join(lists))
    if pending:
        lines.append("Habilidades de conjuros pendientes: " + "; ".join(pending))
    if extras:
        lines.append("Rangos y dones de trasfondo: " + "; ".join(extras))
    lines.append("Equipo: " + "; ".join(
        weapons + ([f"armadura de {armor.lower()}"] if armor != "Ninguna" else []) + bought
        + ["ropa, capa, botas, cinto y vainas"]))
    lines.append(f"Dinero: {cash // 10000} mo, {cash % 10000 // 1000} mp, {cash % 1000 // 100} mb, "
                 f"{cash % 100 // 10} mc, {cash % 10} mh")
    story = " ".join(str(form.get("story", "")).split())
    if story:
        lines.append("Trasfondo: " + words(story, 1200))
    return "\n".join(lines), f"{race} · {job}"


def _count(form, key):
    value = str(form.get(key, "")).strip()
    return int(value) if value.isdecimal() and len(value) <= 3 else 0


def development(form, job):
    """(points spent by category, points needed from the leftovers, points left over) in the apprenticeship."""
    pool, cost = POINTS[job], {1: 1, 2: 3}
    spent = dict.fromkeys(pool, 0)
    for category, skills in CATEGORIES.items():
        for skill in skills:
            added = _count(form, "ap_" + skill)
            spent[category] += added if category == "movimiento" else cost.get(added, 0)
    spent["idiomas"] = sum(cost.get(_count(form, "pl_" + n), 0) for n in LANGUAGES)
    spent["conjuros"] = _count(form, "sp_points")
    spare = sum(max(0, pool[c] - spent[c]) for c in pool)
    needed = cost.get(_count(form, "ap_Percepción"), 0) + sum(
        max(0, total - pool[c]) * (2 if pool[c] else 4) for c, total in spent.items())
    return spent, needed, spare


def limits(form):
    """The most each choice may be now. A background select at 0 takes no new option."""
    race, job = str(form.get("race", "")), str(form.get("job", ""))
    slots = [f"bg{n}" for n in range(SLOTS)]
    ranked = ["ap_" + s for found in CATEGORIES.values() for s in found] + ["ap_Percepción", "sp_points"]
    spoken = [prefix + n for n in LANGUAGES for prefix in ("al_", "pl_")]
    out = dict.fromkeys(ranked + spoken, 0)
    if race not in RACES:
        return {**out, **dict.fromkeys(slots, 0)}
    i = RACES.index(race)
    if sum(bool(form.get(n)) for n in slots) >= BACKGROUND[race]:
        out.update({n: 0 for n in slots if not form.get(n)})

    placed = sum(_count(form, "al_" + n) for n in LANGUAGES)
    for name, who in LANGUAGES.items():
        mine = _count(form, "al_" + name)
        room = 5 - who.get(race, 0) - _count(form, "pl_" + name)
        out["al_" + name] = max(0, min(5, room, LANGUAGE_RANKS[race] - (placed - mine)))
    if job not in PROFESSIONS:
        return out

    def affordable(key, value):
        _, needed, spare = development({**form, key: str(value)}, job)
        _, was_needed, was_spare = development({**form, key: "0"}, job)
        return needed - spare <= max(0, was_needed - was_spare)

    def highest(key, high):
        return max((v for v in range(high + 1) if affordable(key, v)), default=0)

    for category, skills in CATEGORIES.items():
        for skill in skills:
            high = 9 if category == "movimiento" else 2
            if skill in ARMOR_SKILLS:
                born = ADOLESCENCE[skill][i] if skill in ADOLESCENCE else 0
                hobby = 2 * sum(form.get(n) == f"hobby:{skill}" for n in slots)
                high = max(0, min(high, ARMOR_CAP[ARMOR_SKILLS.index(skill)] - born - hobby))
            out["ap_" + skill] = highest("ap_" + skill, high)
    for name, who in LANGUAGES.items():
        room = 5 - who.get(race, 0) - _count(form, "al_" + name)
        out["pl_" + name] = highest("pl_" + name, max(0, min(2, room)))
    out["ap_Percepción"] = highest("ap_Percepción", 2)
    out["sp_points"] = highest("sp_points", 10)
    return out


def choices(form, rolls):
    """The options that may be chosen now in the selects that are not amounts. A select missing here is free."""
    race, job = str(form.get("race", "")), str(form.get("job", ""))
    if race not in RACES or job not in PROFESSIONS:
        return {}
    rolls, i = rolls or {}, RACES.index(race)
    taken = [str(form.get(f"bg{n}", "")) for n in range(SLOTS)]
    out = {}

    prime, realm, _ = PROFESSIONS[job]
    out["realm"] = [] if realm else list(OPEN_LISTS)
    realm = realm or str(form.get("realm", ""))
    points = _count(form, "sp_points")
    wanted = {"sl_young": "young" in rolls and rolls["young"] <= LIST_CHANCE[race],
              "sl_bg": "ability:conjuros" in taken, "sl_app": points > 0, "sl_app2": points > 5}
    for key, on in wanted.items():
        others = {str(form.get(k, "")) for k, used in wanted.items() if used and k != key}
        lists = OPEN_LISTS.get(realm, ()) + OWN_LISTS.get(job, ())
        out[key] = [name for name in lists if name not in others] if on and realm else []

    def ranks(skill):
        born = ADOLESCENCE[skill][i] if skill in ADOLESCENCE else 0
        return born + 2 * taken.count(f"hobby:{skill}") + _count(form, "ap_" + skill)

    out["w1"] = out["w2"] = [name for name, skill in WEAPONS.items()
                             if ranks(skill) or (name in THROWN and ranks("Arrojadizas"))]

    slots = [str(form.get("s_" + s, "")) for s in STATS]
    if "stats" in rolls and sorted(slots) == list("012345"):
        values = {s: rolls["stats"][int(slot)] for s, slot in zip(STATS, slots)}
        if form.get("prime90") == "yes":
            values[prime] = 90
        for n, choice in enumerate(taken):
            for s in STATS:
                values[s] += 2 * (choice == f"stat2:{s}")
                values[s] += choice == "stat1" and s in [form.get(f"bg{n}_{k}") for k in range(3)]
        out["armor"] = [name for n, (name, skill) in enumerate(zip(ARMORS, ARMOR_SKILLS)) if rank_bonus(ranks(skill))
                        + stat_bonus(values[SKILL_STAT[skill]]) + MODS[race][0][STATS.index(SKILL_STAT[skill])]
                        + ARMOR_PENALTY[n] >= -10]
    return out


def budget(form, rolls):
    """What is left to spend with the choices made so far; never refuses."""
    race, job = str(form.get("race", "")), str(form.get("job", ""))
    if race not in RACES:
        return ["Elige una raza para ver tus presupuestos."]
    i = RACES.index(race)
    lines = [f"Opciones de trasfondo: {sum(bool(form.get(f'bg{n}')) for n in range(SLOTS))} de {BACKGROUND[race]}",
             f"Idiomas de adolescencia: {sum(_count(form, 'al_' + n) for n in LANGUAGES)} de {LANGUAGE_RANKS[race]} "
             "rangos; tu raza ya habla " + ", ".join(f"{n} {w[race]}" for n, w in LANGUAGES.items() if race in w),
             "Rangos de adolescencia: " + ", ".join(
                 f"{skill} {row[i]}" for skill, row in ADOLESCENCE.items() if row[i])]
    if job in PROFESSIONS:
        spent, needed, spare = development(form, job)
        lines.append("Puntos de desarrollo (gastados de disponibles): " + ", ".join(
            f"{CATEGORY_NAMES[c]} {spent[c]}/{POINTS[job][c]}" for c in spent)
            + f"; puntos sobrantes usados en transferencias y Percepción: {needed} de {spare}")
    lines.append(f"Dados de desarrollo físico: {body_ranks(form)}")
    if rolls and "young" in rolls:
        lines.append(f"Lista de conjuros de adolescencia ({LIST_CHANCE[race]}%, tirada {rolls['young']}): "
                     + ("conseguida, elígela" if rolls["young"] <= LIST_CHANCE[race] else "no"))
    return lines
