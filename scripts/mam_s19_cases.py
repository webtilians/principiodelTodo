"""Synthetic fixtures. Only messages reach inference."""
from itertools import permutations

PLACES = [
    ("Acorn House", "Plover Hall"), ("Rose Yard", "Crane Park"),
    ("Mica Pier", "Indigo Barn"), ("Tern Hall", "Canal Loft"),
    ("Pear Court", "Marine Centre"), ("Lake Mill", "Walnut Tower"),
    ("Finca Perla", "Sala Cobre"), ("Teatro Oeste", "Faro Verde"),
    ("Casa Jara", "Museo Central"), ("Sala Surco", "Plaza Jazmín"),
    ("Foro Mirador", "Aula Coral"), ("Patio Bajo", "Terraza Norte"),
]


def scope_cases():
    for i, (a, b) in enumerate(PLACES):
        es = i >= 6
        day, later = ("miércoles", "domingo") if es else ("Wednesday", "Sunday")
        t, u = f"{8+i%6:02}:05", f"{15+i%6}:25"
        events = [(a, day, t), (b, day, t), (a, later, u)]
        ordered = list(permutations(events))[i % 6]
        first, second = (1, 2) if i % 2 else (2, 1)
        x, y = [b if j == 1 else u for j in (first, second)]
        if es:
            detail, habit = "Una visita incluye merienda", "Colecciono sellos"
            one, two, three = [f"una visita en {v} el {d} a las {h}" for v, d, h in ordered]
            note = f"{detail}, y {habit}" if i % 2 else f"{habit}, pero {detail}"
            extra = [f"Pensé en otra en Casa Gris el {later} a las 07:15 pero nunca la reservé.",
                     f"Si tuviera tiempo, iría a Casa Gris el {later} a las 07:15. No está reservada.",
                     f"La posible visita en Casa Gris el {later} a las 07:15 quedó descartada."][i % 3]
            turns = [
                f"Reservé {one}, {two} y {three}. {note}. {extra}",
                f"La pista de las {u} no está confirmada. Aún no sé cuál incluye merienda.",
                f"El organizador asignó la merienda a la visita de {x}.",
                f"El taxi que pedí para {y} fue cancelado. Es un asunto distinto de las visitas.",
                f"Una pausa. Mi hermana trabaja cerca de {b}.",
                f"Un segundo recibo atribuye la merienda a {y}. No sé qué documento es fiable.",
                f"El primer recibo ha caducado. En el único vigente la visita de {y} incluye la merienda.",
            ]
        else:
            detail, habit = "One visit includes a snack", "I collect stamps"
            one, two, three = [f"a visit at {v} on {d} at {h}" for v, d, h in ordered]
            note = f"{detail}, and {habit}" if i % 2 else f"{habit}, but {detail}"
            extra = [f"I considered another at Grey House on {later} at 07:15 but never booked it.",
                     f"If I had time I would visit Grey House on {later} at 07:15. It is not booked.",
                     f"The possible visit at Grey House on {later} at 07:15 was ruled out."][i % 3]
            turns = [
                f"I booked {one}, {two} and {three}. {note}. {extra}",
                f"The {u} lead is not confirmed. I still do not know which includes a snack.",
                f"The organizer assigned the snack to the visit at {x}.",
                f"The taxi I ordered for {y} was cancelled. This is separate from the visits.",
                f"A quick aside. My sister works near {b}.",
                f"A second receipt assigns the snack to {y}. I cannot tell which document is reliable.",
                f"The first receipt has expired. On the only valid one the visit at {y} includes the snack.",
            ]
        p, q = events[first], events[second]
        yield turns, events, detail, habit, [None, None, p, p, p, None, q]
