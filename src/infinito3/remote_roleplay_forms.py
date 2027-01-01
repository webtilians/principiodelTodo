"""The guided character forms: only the manual's options can be chosen. The server validates them again."""
from html import escape as e

from . import remote_roleplay_merp as merp, remote_roleplay_v20 as v20

HEAD = """<span data-sheet hidden></span>
<p><button type="button" data-random>🎲 Ficha al azar</button></p>
<p>Rellena toda la ficha siguiendo las reglas, con tus dados. Puedes cambiar lo que quieras antes de crearla. Lo que
ya has tirado no se vuelve a tirar.</p>
<label>Nombre<input required name="name" maxlength="50"></label>
<label>Avatar (una imagen tuya o del personaje)<input type="file" accept="image/*" data-avatar></label>
<input type="hidden" name="avatar">"""
FOOT = """<label>Historia y carácter<textarea name="story" maxlength="1200"></textarea></label>
<div data-guide><p data-problem role="status"></p>
<details open><summary>Puntos por repartir</summary><output data-budget></output></details></div>
<button>Crear personaje</button> <button type="button" data-clear>Vaciar la ficha</button>"""


def shown(group, held):
    """What a thrown group says to the player; empty until it is thrown."""
    value = (held or {}).get(group)
    if value is None:
        return ""
    if group == "spells":
        return f"{', '.join(map(str, value['dice']))} (con {value['points']} puntos)"
    if isinstance(value, list):
        return ", ".join(map(str, value)) + (f" = {sum(value)}" if group == "tough" else "")
    return str(value)


def throw(group, label, held):
    return (f'<p><button type="button" data-throw="{group}">🎲 {label}</button>'
            f'<output data-dice="{group}" aria-live="polite">{e(shown(group, held))}</output></p>')


def options(values, blank="—"):
    first = f'<option value="">{blank}</option>' if blank is not None else ""
    return first + "".join(f'<option value="{e(str(v))}">{e(str(t))}</option>' for v, t in values)


def select(label, name, values, blank="—", more=""):
    return f'<label>{label}<select name="{e(name)}"{more}>{options(values, blank)}</select></label>'


def same(names):
    return [(n, n) for n in names]


def amount(label, name, low, high):
    return select(label, name, [(n, n) for n in range(low, high + 1)], None)


def part(title, inner, opened=True):
    return f'<details{" open" if opened else ""}><summary><b>{title}</b></summary>{inner}</details>'


def grid(inner):
    return f'<div class="stats">{inner}</div>'


def background_choices():
    groups = (
        ("Rangos de afición", [(f"hobby:{s}", f"+2 rangos en {s}") for s in merp.SKILLS]
         + [(f"hobby2:{s}", f"+5 rangos en {s} (secundaria)") for s in merp.SECONDARY]),
        ("Características", [(f"stat2:{s}", f"+2 a {merp.STAT_NAMES[s]}") for s in merp.STATS]
         + [("stat1", "+1 a tres características")]),
        ("Idiomas", [(f"lang:{n}", f"{n} a rango 5") for n in merp.LANGUAGES]),
        ("Habilidades especiales", [(f"skill5:{s}", f"+5 en {s}") for s in merp.SKILLS]
         + [(f"sec15:{s}", f"+15 en {s} (secundaria)") for s in merp.SECONDARY]
         + [(f"ability:animal={a}", f"Empatía animal: {a}") for a in merp.ANIMALS]
         + [(f"ability:resistencia={r}", f"Resistencia: {r}") for r in merp.RR]
         + [(f"ability:{k}", v) for k, v in merp.ABILITIES.items() if k not in ("animal", "resistencia")]),
        ("Objetos especiales", [(f"item10:{s}", f"Objeto +10 en {s}") for s in merp.SKILLS]
         + [(f"item15:{s}", f"Objeto +15 en {s}") for s in merp.SKILLS]
         + [("adder:1", "Objeto +1 conjuro al día"), ("adder:2", "Objeto +2 conjuros al día")]
         + [(f"daily:{n}", f"Objeto de conjuro diario de nivel {n}") for n in range(1, 5)]),
        ("Dinero", [("money", "Tirada de dinero")]))
    return '<option value="">—</option>' + "".join(
        f'<optgroup label="{title}">{options(found, None)}</optgroup>' for title, found in groups)


def merp_form(form, rolls):
    if not rolls or "stats" not in rolls:
        return ('<p>Reglas de MERP, sección 3. Primero se tiran las seis características (las tiradas por debajo de '
                '20 se repiten). Se tiran una sola vez.</p>' + form("throw", '<input type="hidden" name="group" value="stats"><button>🎲 Tirar las características</button>'))
    stats = [(i, f"{v}  (tirada {i + 1})") for i, v in enumerate(rolls["stats"])]
    assign = grid("".join(select(f"{merp.STAT_NAMES[s]} ({s})", "s_" + s, stats) for s in merp.STATS))
    chosen = background_choices()
    three = same(merp.STATS)
    background = "".join(
        f'<label>Opción {i + 1}<select name="bg{i}" data-background>{chosen}</select></label>'
        f'<div class="stats" data-three="bg{i}" hidden>'
        + "".join(select("+1", f"bg{i}_{n}", three) for n in range(3)) + "</div>" for i in range(merp.SLOTS))
    tongues = "".join(f"<p><b>{e(n)}</b></p>" + grid(amount("Adolescencia", "al_" + n, 0, 5)
                                                    + amount("Aprendizaje", "pl_" + n, 0, 2)) for n in merp.LANGUAGES)
    skills = "".join(
        f"<p><b>{merp.CATEGORY_NAMES[c]}</b></p>"
        + grid("".join(amount(s, "ap_" + s, 0, 9 if c == "movimiento" else 2) for s in found))
        for c, found in merp.CATEGORIES.items()) + grid(amount("Percepción", "ap_Percepción", 0, 2))
    realms = "".join(f'<optgroup label="Abiertas de {r}">{options(same(found), None)}</optgroup>'
                     for r, found in merp.OPEN_LISTS.items())
    realms += "".join(f'<optgroup label="{j}">{options(same(found), None)}</optgroup>'
                      for j, found in merp.OWN_LISTS.items())
    spell = lambda label, name: f'<label>{label}<select name="{name}"><option value="">—</option>{realms}</select></label>'
    weapons = same(merp.WEAPONS)
    shop = "".join(f'<label><input type="checkbox" name="buy{n}" value="yes"> {e(item)} ({price / 1000:g} mp)</label>'
                   for n, (item, price) in enumerate(merp.SHOP.items()))
    return form("character", HEAD + part("1. Raza y profesión", grid(
        select("Raza", "race", same(merp.RACES)) + select("Profesión", "job", same(merp.PROFESSIONS))
        + select("Reino (solo Guerrero o Explorador)", "realm", same(merp.OPEN_LISTS))))
        + part("2. Características", "<p>Tus tiradas: " + ", ".join(map(str, rolls["stats"]))
               + ".</p>" + assign + throw("appearance", "Tirar apariencia (1D100, se suma el bono de Presencia)", rolls)
               + '<label><input type="checkbox" name="prime90" value="yes"> Cambiar por 90 la característica '
                 "principal de mi profesión</label>")
        + part("3. Opciones de trasfondo", background + "<p>El dinero se tira cuando ya has elegido la opción; "
               "después no puedes quitarla.</p>" + throw("coins", "Tirar el dinero de trasfondo", rolls), False)
        + part("4. Idiomas", tongues, False)
        + part("5. Aprendizaje: puntos de desarrollo",
               "<p>Elige antes raza y profesión: hasta entonces no se pueden poner rangos.</p>"
               "<p>1 punto da 1 rango y 3 puntos dan 2 (en movimiento, cada punto un rango). Los sobrantes se "
               "transfieren a 2 por 1, o a 4 por 1 donde tu profesión no tiene puntos.</p>" + skills
               + "<p>Elige tus rangos antes de tirar la vida: se lanza un D10 por rango.</p>"
               + throw("tough", "Tirar desarrollo físico (puntos de vida)", rolls), False)
        + part("6. Listas de conjuros", throw("young", "Tirar lista de adolescencia (1D100)", rolls) + spell("Lista de adolescencia (si la tirada la dio)", "sl_young")
               + spell("Lista extra (opción de trasfondo)", "sl_bg")
               + amount("Puntos en listas (cada uno, 20%)", "sp_points", 0, 10)
               + spell("Lista en la que gastas puntos", "sl_app") + spell("Segunda lista (más de 5 puntos)", "sl_app2")
               + throw("spells", "Tirar las listas en las que gastas puntos", rolls),
               False)
        + part("7. Equipo inicial", "<p>2 monedas de oro más el dinero de trasfondo.</p>"
               + grid(select("Arma 1", "w1", weapons) + select("Arma 2", "w2", weapons)
                      + select("Armadura", "armor", same(merp.ARMORS), None)) + shop, False)
        + FOOT)


def vampire_form(form, rolls=None):
    def priority(prefix, groups, amounts):
        return grid("".join(select(f"{('Primaria', 'Secundaria', 'Terciaria')[i]} ({amount})", f"{prefix}{i}",
                                   same(groups)) for i, amount in enumerate(amounts)))

    def traits(names, low, high):
        return grid("".join(amount(e(n), n, low, high) for n in names))

    archetypes = same(v20.ARCHETYPES)
    attributes = priority("pa", v20.ATTRIBUTES, (7, 5, 3)) + "".join(
        f"<p><b>{group}</b></p>" + traits(names, 1, 5) for group, names in v20.ATTRIBUTES.items())
    abilities = priority("ph", v20.ABILITIES, (13, 9, 5)) + "".join(
        f"<p><b>{group}</b></p>" + traits(names, 0, 5) for group, names in v20.ABILITIES.items())
    return form("character", HEAD + part("1. Concepto, clan y arquetipos", grid(
        select("Clan", "clan", same(v20.CLANS)) + select("Naturaleza", "nature", archetypes)
        + select("Conducta", "demeanor", archetypes))
        + '<label>Concepto<input name="concept" maxlength="40" placeholder="periodista, matón, anticuaria"></label>'
        + '<label>Sire (opcional)<input name="sire" maxlength="50"></label>')
        + part("2. Atributos (7/5/3)", "<p>Elige primero la prioridad de cada grupo: hasta entonces no se pueden marcar puntos.</p>"
               + attributes + "<p>Los Nosferatu tienen Apariencia 0.</p>")
        + part("3. Habilidades (13/9/5, máximo 3; para pasar de 3, puntos gratuitos)", abilities, False)
        + part("4. Disciplinas (3, del clan)", traits(v20.DISCIPLINES, 0, 5), False)
        + part("5. Trasfondos (5)", traits(v20.BACKGROUNDS, 0, 5), False)
        + part("6. Virtudes (7)", traits(v20.VIRTUES, 1, 5), False)
        + part("7. Puntos gratuitos (15)",
               "<p>Se desbloquean cuando has repartido todos los puntos anteriores. Entonces puedes subir cualquier "
               "rasgo pagando: atributo 5, habilidad 2, disciplina 7, trasfondo 1, virtud 2.</p>" + grid(amount("Humanidad adicional (2 cada punto)", "humanity", 0, 7)
                                                   + amount("Voluntad adicional (1 cada punto)", "willpower", 0, 9)),
               False)
        + part("8. Sangre inicial", "<p>Con cuánta sangre empiezas la primera noche (hasta tu máximo por generación)."
               "</p>" + throw("blood", "Tirar el dado de sangre (1D10)", rolls))
        + '<label>Equipo<input name="gear" maxlength="400" placeholder="móvil, navaja, coche"></label>' + FOOT)
