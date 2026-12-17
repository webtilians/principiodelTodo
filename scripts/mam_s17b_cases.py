"""Fresh, synthetic EN/ES histories. Gold never enters inference."""
from itertools import permutations

PAIRS = [
    ("Ivy Pier", "Aspen House"), ("Silver Park", "Marble Room"),
    ("Orchid Point", "Maple Barn"), ("River Theatre", "Snow Court"),
    ("Ash Garden", "Moss Hill"), ("Dove Space", "Copper Gate"),
    ("Sala Nacar", "Patio del Sur"), ("Casa Azul", "Foro del Sol"),
    ("Teatro Luna", "Plaza Mayor"), ("Centro Norte", "Sala Alba"),
    ("Villa Rosa", "Aula Verde"), ("Sala Sur", "Faro Rojo"),
]


def fresh():
    for i, (a, b) in enumerate(PAIRS):
        es, explicit = i >= 6, i % 2 == 0
        t, u = f"{8+i%6:02}:20", f"{15+i%6}:55"
        d, e = ("lunes", "jueves") if es else ("Monday", "Thursday")
        events = [(a, d, t), (b, d, t), (a, e, u)]
        order = list(permutations(events))[i % 6]
        first, last = (1, 2) if i % 3 else (2, 1)
        x, y = [b if j == 1 else u for j in (first, last)]
        if es:
            detail, pref = "Una cita requiere acreditación", "Me gusta el ajedrez"
            entries = [f"una cita en {v} el {day} a las {h}" for v, day, h in order]
            intro = f"Tengo {entries[0]}, {entries[1]} y {entries[2]}. {pref}. {detail}."
            if explicit:
                intro += f" La acreditación corresponde a {x}."
            turns = [
                intro,
                f"Por cierto, mi amiga vive cerca de {b}." if explicit else
                f"No es la cita en {a} el {d} a las {t}. Todavía no sé cuál de las otras dos es.",
                f"He confirmado que lo de la acreditación corresponde a {x}.",
                f"Otra lista atribuye la acreditación a {y}. No sé qué versión es correcta.",
                f"Corrección definitiva. No es {x}; la acreditación corresponde solo a {y}.",
            ]
        else:
            detail, pref = "One visit requires a permit", "I enjoy sailing"
            entries = [f"a visit at {v} on {day} at {h}" for v, day, h in order]
            intro = f"I have {entries[0]}, {entries[1]} and {entries[2]}. {pref}. {detail}."
            if explicit:
                intro += f" The permit applies to {x}."
            turns = [
                intro,
                f"By the way, my friend lives near {b}." if explicit else
                f"It is not the visit at {a} on {d} at {t}. I still cannot choose between the other two.",
                f"I checked the permit requirement. It belongs to {x}.",
                f"Another list assigns the permit to {y}. I cannot tell which list is right.",
                f"Final correction. Not {x}; the permit applies only to {y}.",
            ]
        initial = events[first] if explicit else None
        yield turns, events, detail, pref, [initial, initial, events[first], None, events[last]]
