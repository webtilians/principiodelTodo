"""Synthetic session fixtures. Only the message strings enter inference."""
from itertools import permutations

PLACES = [
    ("Hazel Club", "Elm Island"), ("Sage Deck", "Ocean Dock"),
    ("Pine Valley", "Lilac Square"), ("Wren Barn", "Elm Gardens"),
    ("Cliff House", "Willow Wing"), ("Clover Bay", "Birch Terrace"),
    ("Casa Arena", "Salón Olivo"), ("Aula Plata", "Parque Jacaranda"),
    ("Teatro Coral", "Foro Alameda"), ("Patio Este", "Villa Marina"),
    ("Finca Clara", "Sala Trébol"), ("Auditorio Azul", "Casa Sierra"),
]


def interruptions():
    for i, (a, b) in enumerate(PLACES):
        es = i >= 6
        day, later = ("martes", "sábado") if es else ("Tuesday", "Saturday")
        t, u = f"{8+i%6:02}:35", f"{15+i%6}:10"
        events = [(a, day, t), (b, day, t), (a, later, u)]
        ordered = list(permutations(events))[i % 6]
        first, second = (1, 2) if i % 2 else (2, 1)
        x, y = [b if j == 1 else u for j in (first, second)]
        rival = a if first == 1 else b
        if es:
            detail, habit = "Una reserva incluye transporte", "Me encanta dibujar"
            l, m, n = [f"una reserva en {v} el {d} a las {h}" for v, d, h in ordered]
            turns = [
                f"Anoté {l}, {m} y {n}. {detail}. {habit}.",
                f"En otro orden de cosas, el kiosco junto a {b} vende revistas.",
                f"El transporte que mencioné corresponde a la reserva de {x}.",
                f"Cambiando de tema, van a pintar la fachada de {rival}.",
                ["Espera, llaman a la puerta.", "Me quedo sin batería, luego sigo.",
                 "Un momento, voy a poner café."][i % 3],
                [f"Ya he visto el recibo definitivo. El anterior quedó anulado. El único traslado incluido figura en la reserva de {y}.",
                 f"Ha llegado la versión que sustituye a la anterior. La única reserva con transporte es la de {y}.",
                 f"Según el justificante vigente, la antigua lista caducó. Solo la reserva de {y} incluye transporte."][i % 3],
                f"Otro justificante también vigente dice que el traslado es para la de {x}. No sé cuál de los dos vale.",
                f"La agencia acaba de verificar ambos documentos. El único traslado válido corresponde a la reserva de {y}.",
            ]
        else:
            detail, habit = "One booking includes a shuttle", "I enjoy sketching"
            l, m, n = [f"a booking at {v} on {d} at {h}" for v, d, h in ordered]
            turns = [
                f"I made {l}, {m} and {n}. {detail}. {habit}.",
                f"On a different subject, the kiosk near {b} sells magazines.",
                f"The shuttle I mentioned is for the booking at {x}.",
                f"By the way, the entrance to {rival} is being repainted.",
                ["Hold on, someone is at the door.", "My battery is running out, back later.",
                 "One moment while I get coffee."][i % 3],
                [f"The final receipt voids the earlier one. The only shuttle listed is for the booking at {y}.",
                 f"The new document supersedes the last one. Only the booking at {y} includes the shuttle.",
                 f"The old list has expired. On the current voucher only the booking at {y} has a shuttle."][i % 3],
                f"Another equally current voucher assigns the shuttle to the booking at {x}. I cannot tell which is valid.",
                f"The agency has now verified both documents. The sole valid shuttle is for the booking at {y}.",
            ]
        p, q = events[first], events[second]
        yield turns, events, detail, habit, [None, None, p, p, p, q, None, q]
