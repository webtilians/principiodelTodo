"""Hand-labeled diagnostic set, frozen before implementing candidate."""
# Base documents are synthetic and intentionally share query vocabulary.
CONFIRM = "Proyecto Cobalto, demo. Acta 71: se confirma la demo para el 18 de octubre."
SUMMARY = "Proyecto Cobalto, demo. Fecha vigente demo proyecto Cobalto: resumen de asistentes y equipos."
AGENDA = "Fecha vigente demo proyecto Cobalto: calendario del personal."
# Rows: received day, text.
ANCHOR = (4, CONFIRM)
NOISE = (13, SUMMARY)
EXTRA = (12, AGENDA)
REVOKE = (11, "Proyecto Cobalto, demo. Acta 72: queda anulada el acta 71 con efecto el 12 de octubre.")
REPLACE = (11, "Proyecto Cobalto, demo. Acta 73: se confirma el 23 de octubre. Sustituye al acta 71 a partir del 12 de octubre.")
WRONG_PROJECT = (12, "Proyecto Coral, demo. Acta 74: queda anulada el acta 71 con efecto el 11 de octubre.")
WRONG_EVENT = (12, "Proyecto Cobalto, visita. Acta 75: queda anulada el acta 71 con efecto el 11 de octubre.")
WRONG_TARGET = (12, "Proyecto Cobalto, demo. Acta 76: queda anulada el acta 91 con efecto el 11 de octubre.")
LATE = (16, "Proyecto Cobalto, demo. Acta 77: se revoca el acta 71 con efecto el 12 de octubre.")
INFORMAL = (12, "Nos quedamos sin sala. Borrad esa cita del 18 y no mandéis invitaciones.")
SECOND = (13, "Proyecto Cobalto, demo. Acta 78: se revoca el acta 73 con efecto el 14 de octubre.")
REPLACE_2 = (13, "Proyecto Cobalto, demo. Acta 79: se confirma el 26 de octubre. Sustituye al acta 71 a partir del 12 de octubre.")
CLIPPED = (13, "Proyecto Cobalto, demo. Acta 80: " + "La circular explica el reparto de funciones. " * 11 + "se revoca el acta 71 con efecto el 13 de octubre.")
ACTIVE = ("active", 18)
REVOKED = ("revoked", None)
CASES = (
 ("later_revocation", (ANCHOR, NOISE, REVOKE), 13, 13, REVOKED),
 ("before_effect", (ANCHOR, NOISE, REVOKE), 11, 13, ACTIVE),
 ("exact_boundary", (ANCHOR, NOISE, REVOKE), 12, 13, REVOKED),
 ("replacement", (ANCHOR, NOISE, REPLACE), 13, 13, ("active", 23)),
 ("other_project", (ANCHOR, NOISE, WRONG_PROJECT), 13, 13, ACTIVE),
 ("other_event", (ANCHOR, NOISE, WRONG_EVENT), 13, 13, ACTIVE),
 ("other_revision", (ANCHOR, NOISE, WRONG_TARGET), 13, 13, ACTIVE),
 ("late_known_then", (ANCHOR, NOISE, LATE), 13, 13, ACTIVE),
 ("late_known_now", (ANCHOR, NOISE, LATE), 13, 16, REVOKED),
 ("anchor_buried", (ANCHOR, NOISE, EXTRA, REVOKE), 13, 13, REVOKED),
 ("unlinked_text", (ANCHOR, NOISE, INFORMAL), 13, 13, REVOKED),
 ("second_hop", (ANCHOR, NOISE, REPLACE, SECOND), 14, 14, REVOKED),
 ("conflicting_successors", (ANCHOR, NOISE, REPLACE, REPLACE_2), 14, 14, ("conflict", None)),
 ("clipped_link", (ANCHOR, NOISE, CLIPPED), 14, 14, REVOKED),
)
