"""Labels for new paired DEV corpora, frozen before the comparison."""
# Each pair contains the left corpus and adds a hidden update on the right.
# Dates, revision numbers and notices are new, and scope matches kit #254.
def anchor(rev, day):
    return 3, f"Proyecto Cobalto, demo. Acta {rev}: se confirma la demo para el {day} de octubre."

NOISE = 13, "Proyecto Cobalto, demo. Fecha vigente demo proyecto Cobalto: resumen general para asistentes."
PAIRS = (
    ("informal", (anchor(91, 16), NOISE),
     (12, "Ya no reservéis la sala para el 16. Cancelamos esa cita y avisaremos de otra."),
     ("active", 16), ("revoked", None)),
    ("long_clause", (anchor(92, 17), NOISE),
     (12, "Proyecto Cobalto, demo. Acta 97: " + "El equipo hará turnos por grupos de asistentes. " * 11
      + "Se revoca el acta 92 con efecto el 13 de octubre."),
     ("active", 17), ("revoked", None)),
    ("second_hop", (anchor(93, 18), NOISE,
                    (8, "Proyecto Cobalto, demo. Acta 95: se confirma el 24 de octubre. "
                        "Sustituye al acta 93 a partir del 10 de octubre.")),
     (13, "Proyecto Cobalto, demo. Acta 98: se revoca el acta 95 con efecto el 14 de octubre."),
     ("active", 24), ("revoked", None)),
    ("other_event_control", (anchor(94, 19), NOISE),
     (12, "Proyecto Cobalto, visita. Acta 99: se revoca el acta 94 con efecto el 13 de octubre."),
     ("active", 19), ("active", 19)),
)
