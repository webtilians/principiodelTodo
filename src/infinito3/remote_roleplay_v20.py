"""Character creation for Vampire: The Masquerade, 20th anniversary edition. The point budgets (7/5/3, 13/9/5,
3, 5, 7 and 15 freebies) and the trait names are those of the official Spanish sheet. The rest (limits, freebie
costs, clan disciplines, generation and blood) follows the core book and has not been checked against a copy."""
import secrets

from .remote_roleplay import check, words

ATTRIBUTES = dict(Físicos=("Fuerza", "Destreza", "Resistencia"), Sociales=("Carisma", "Manipulación", "Apariencia"),
                  Mentales=("Percepción", "Inteligencia", "Astucia"))
ABILITIES = dict(
    Talentos=("Alerta", "Atletismo", "Callejeo", "Consciencia", "Empatía", "Expresión", "Intimidación", "Liderazgo",
              "Pelea", "Subterfugio"),
    Técnicas=("Armas de Fuego", "Artesanía", "Conducir", "Etiqueta", "Interpretación", "Latrocinio",
              "Pelea con Armas", "Sigilo", "Supervivencia", "Trato con Animales"),
    Conocimientos=("Academicismo", "Ciencias", "Finanzas", "Informática", "Investigación", "Leyes", "Medicina",
                   "Ocultismo", "Política", "Tecnología"))
CLANS = {
    "Assamita": ("Celeridad", "Extinción", "Ofuscación"), "Brujah": ("Celeridad", "Potencia", "Presencia"),
    "Gangrel": ("Animalismo", "Fortaleza", "Protean"), "Giovanni": ("Dominación", "Nigromancia", "Potencia"),
    "Lasombra": ("Dominación", "Obtenebración", "Potencia"), "Malkavian": ("Auspex", "Demencia", "Ofuscación"),
    "Nosferatu": ("Animalismo", "Ofuscación", "Potencia"), "Ravnos": ("Animalismo", "Fortaleza", "Quimerismo"),
    "Seguidores de Set": ("Ofuscación", "Presencia", "Serpentis"), "Toreador": ("Auspex", "Celeridad", "Presencia"),
    "Tremere": ("Auspex", "Dominación", "Taumaturgia"), "Tzimisce": ("Animalismo", "Auspex", "Vicisitud"),
    "Ventrue": ("Dominación", "Fortaleza", "Presencia"), "Caitiff": ()}
CAITIFF = ("Animalismo", "Auspex", "Celeridad", "Dominación", "Fortaleza", "Ofuscación", "Potencia", "Presencia")
DISCIPLINES = tuple(sorted({d for found in CLANS.values() for d in found} | set(CAITIFF)))
BACKGROUNDS = ("Aliados", "Contactos", "Criados", "Dominio", "Fama", "Generación", "Identidad Alternativa",
               "Influencia", "Mentor", "Posición", "Rebaño", "Recursos")
VIRTUES = ("Conciencia", "Autocontrol", "Coraje")
ARCHETYPES = ("Arquitecto", "Autócrata", "Bon Vivant", "Bravucón", "Bufón", "Caballero", "Camaleón", "Capitalista",
              "Celebrante", "Competidor", "Confabulador", "Conformista", "Cuidador", "Director", "Excéntrico",
              "Fanático", "Gallardo", "Juez", "Masoquista", "Monstruo", "Niño", "Pedagogo", "Penitente",
              "Perfeccionista", "Rebelde", "Solitario", "Superviviente", "Tradicionalista", "Vividor", "Visionario")
# Generation: (maximum blood pool, points per turn).
BLOOD = {13: (10, 1), 12: (11, 1), 11: (12, 1), 10: (13, 1), 9: (14, 2), 8: (15, 3)}
FREEBIES = 15


DICE = ("blood",)


def throw(group, form, held, die=lambda sides: secrets.randbelow(sides) + 1):
    """The one die of a new vampire, the blood it starts with: thrown once."""
    return dict(held, blood=held["blood"]) if "blood" in held else dict(held, blood=die(10))


def dots(form, key, low, high):
    value = str(form.get(key, "") or low).strip()
    check(value.isdecimal() and len(value) <= 2 and low <= int(value) <= high, f"«{key}» va de {low} a {high}.")
    return int(value)


def pick(form, key, options, what):
    value = str(form.get(key, ""))
    check(value in options, f"Elige {what}.")
    return value


def build(form, rolls):
    """The sheet of the form's dots, or Refused naming the first rule they break."""
    clan = pick(form, "clan", CLANS, "un clan")
    nature = pick(form, "nature", ARCHETYPES, "la naturaleza")
    demeanor = pick(form, "demeanor", ARCHETYPES, "la conducta")
    concept = str(form.get("concept", "")).strip()
    check(concept, "Escribe el concepto del personaje.")
    concept = words(concept, 40)
    spent = []  # (what, freebies)

    def priority(prefix, groups, amounts):
        chosen = [pick(form, f"{prefix}{n}", groups, "el orden de prioridad") for n in range(3)]
        check(len(set(chosen)) == 3, "Cada grupo recibe una prioridad distinta.")
        return dict(zip(chosen, amounts))

    values = {}
    for group, amount in priority("pa", ATTRIBUTES, (7, 5, 3)).items():
        total = 0
        for name in ATTRIBUTES[group]:
            ugly = clan == "Nosferatu" and name == "Apariencia"
            values[name] = 0 if ugly else dots(form, name, 1, 5)
            total += max(0, values[name] - 1)
        check(total >= amount, f"Atributos {group.lower()}: te faltan {amount - total} puntos.")
        spent.append((f"atributos {group.lower()}", 5 * (total - amount)))
    for group, amount in priority("ph", ABILITIES, (13, 9, 5)).items():
        for name in ABILITIES[group]:
            values[name] = dots(form, name, 0, 5)
        base = sum(min(values[name], 3) for name in ABILITIES[group])
        over = sum(max(values[name] - 3, 0) for name in ABILITIES[group])
        check(base >= amount, f"{group}: te faltan {amount - base} puntos (ninguna pasa de 3 sin puntos gratuitos).")
        spent.append((group.lower(), 2 * (over + base - amount)))

    allowed = CLANS[clan] or CAITIFF
    powers = {name: dots(form, name, 0, 5) for name in DISCIPLINES if form.get(name)}
    powers = {name: value for name, value in powers.items() if value}
    check(set(powers) <= set(allowed), f"Las disciplinas de {clan} son: {', '.join(allowed)}.")
    total = sum(powers.values())
    check(total >= 3, f"Disciplinas: te faltan {3 - total} puntos.")
    spent.append(("disciplinas", 7 * (total - 3)))

    backgrounds = {name: dots(form, name, 0, 5) for name in BACKGROUNDS}
    total = sum(backgrounds.values())
    check(total >= 5, f"Trasfondos: te faltan {5 - total} puntos.")
    spent.append(("trasfondos", total - 5))

    virtues = {name: dots(form, name, 1, 5) for name in VIRTUES}
    total = sum(virtues.values()) - 3
    check(total >= 7, f"Virtudes: te faltan {7 - total} puntos.")
    spent.append(("virtudes", 2 * (total - 7)))

    extra_humanity, extra_will = dots(form, "humanity", 0, 10), dots(form, "willpower", 0, 10)
    humanity = virtues["Conciencia"] + virtues["Autocontrol"] + extra_humanity
    will = virtues["Coraje"] + extra_will
    check(humanity <= 10 and will <= 10, "Humanidad y Fuerza de Voluntad no pasan de 10.")
    spent += [("Humanidad", 2 * extra_humanity), ("Fuerza de Voluntad", extra_will)]

    used = sum(cost for _, cost in spent)
    check(used <= FREEBIES, f"Gastas {used} puntos gratuitos y solo hay {FREEBIES}: "
          + ", ".join(f"{what} {cost}" for what, cost in spent if cost) + ".")

    check(rolls and "blood" in rolls, "Falta tirar el dado de sangre inicial.")
    generation = 13 - backgrounds["Generación"]
    pool, per_turn = BLOOD[generation]

    def listed(names, found):
        return ", ".join(f"{name} {found[name]}" for name in names if found[name])

    lines = [f"{clan} · {concept}", f"Naturaleza: {nature}", f"Conducta: {demeanor}", f"Generación: {generation}ª"]
    sire = " ".join(str(form.get("sire", "")).split())
    if sire:
        lines.append("Sire: " + words(sire, 50))
    lines += [f"Atributos {group.lower()}: " + ", ".join(f"{n} {values[n]}" for n in names)
              for group, names in ATTRIBUTES.items()]
    lines += [f"Habilidades ({group.lower()}): {listed(names, values)}"
              for group, names in ABILITIES.items() if listed(names, values)]
    lines += ["Disciplinas: " + listed(allowed, {**dict.fromkeys(allowed, 0), **powers}),
              "Trasfondos: " + listed(BACKGROUNDS, backgrounds),
              "Virtudes: " + listed(VIRTUES, virtues), f"Humanidad: {humanity}",
              f"Fuerza de Voluntad: {will}",
              f"Reserva de sangre: {min(rolls['blood'], pool)} de {pool} (gasta {per_turn} por turno)",
              "Salud: 7 niveles (Magullado 0, Lastimado -1, Lesionado -1, Herido -2, Malherido -2, Tullido -5, "
              "Incapacitado)", f"Puntos gratuitos sin gastar: {FREEBIES - used}"]
    for key, label, size in (("gear", "Equipo", 400), ("story", "Trasfondo", 1200)):
        text = " ".join(str(form.get(key, "")).split())
        if text:
            lines.append(f"{label}: " + words(text, size))
    return "\n".join(lines), f"{clan} · {concept}"


def budget(form, rolls=None):
    """What is left to spend with the dots placed so far; never refuses."""
    def n(key, floor=0):
        value = str(form.get(key, "")).strip()
        return max(floor, int(value)) if value.isdecimal() and len(value) <= 2 else floor

    free, lines = 0, []
    for prefix, groups, amounts, cost, floor in (("pa", ATTRIBUTES, (7, 5, 3), 5, 1),
                                                 ("ph", ABILITIES, (13, 9, 5), 2, 0)):
        priority = {str(form.get(f"{prefix}{i}", "")): amount for i, amount in enumerate(amounts)}
        for group, names in groups.items():
            spent = over = 0
            for name in names:
                value = n(name, floor)
                if name == "Apariencia" and form.get("clan") == "Nosferatu":
                    value = 1
                spent += min(value, 3) - floor if prefix == "ph" else value - floor
                over += max(value - 3, 0) if prefix == "ph" else 0
            amount = priority.get(group)
            lines.append(f"{group}: {spent} de {amount if amount else '?'}")
            if amount:
                free += cost * (over + max(spent - amount, 0))
    for label, names, amount, cost, floor in (("Disciplinas", DISCIPLINES, 3, 7, 0),
                                              ("Trasfondos", BACKGROUNDS, 5, 1, 0), ("Virtudes", VIRTUES, 7, 2, 1)):
        spent = sum(n(name, floor) - floor for name in names)
        lines.append(f"{label}: {spent} de {amount}")
        free += cost * max(spent - amount, 0)
    free += 2 * n("humanity") + n("willpower")
    lines.append(f"Puntos gratuitos gastados: {free} de {FREEBIES}")
    clan = str(form.get("clan", ""))
    if clan in CLANS:
        lines.append(f"Disciplinas de {clan}: " + ", ".join(CLANS[clan] or CAITIFF))
    return lines
