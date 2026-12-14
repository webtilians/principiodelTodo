# New DEV examples; labels set before implementing the reader.
# Dates in October 2026. Project + event supplied on the query, not each document.
# (ID, receipt day, golden action, effective day, event day, revision, target, relevant, text)
ROWS = [
 ("A", 3, "confirm", 3, 20, "51", None, True, "Proyecto Cobalto, demo. Acta 51: se confirma la demo para el 20 de octubre. Avisad al equipo."),
 ("B", 8, "revoke", 10, None, "52", "51", True, "Proyecto Cobalto, demo. Acta 52: queda anulada el acta 51 con efecto el 10 de octubre."),
 ("C", 9, "confirm", 15, 24, "53", "51", True, "Proyecto Cobalto, demo. Acta 53: se confirma el 24 de octubre. Sustituye al acta 51 a partir del 15 de octubre."),
 ("D", 10, "propose", 10, 25, "54", None, True, "Proyecto Cobalto, demo. Acta 54: se propone el 25 de octubre; sigue pendiente de aprobación."),
 ("E", 11, "revoke", 11, None, "55", "51", False, "Proyecto Ámbar, demo. Acta 55: queda anulada el acta 51 con efecto el 11 de octubre."),
 ("F", 11, "revoke", 11, None, "56", "51", False, "Proyecto Cobalto, visita. Acta 56: queda anulada el acta 51 con efecto el 11 de octubre."),
 ("G", 14, "revoke", 10, None, "57", "51", True, "Proyecto Cobalto, demo. Acta 57: se revoca el acta 51 con efecto el 10 de octubre. La nota llegó el 14."),
 ("H", 12, "revoke", 12, None, "58", "51", True, "Proyecto Cobalto, demo. Acta 58: borrad esa anotación y no aviséis a nadie para el día de la demo."),
 ("I", 12, "confirm", 12, 27, "59", None, True, "Proyecto Cobalto, demo. Acta 59: damos por cerrada la cita para el 27 de octubre. La sala está reservada."),
 ("J", 12, "revoke", 12, None, "60", "54", True, "Proyecto Cobalto, demo. Acta 60: se revoca el acta 54 con efecto el 12 de octubre."),
 ("K", 12, "confirm", 12, 21, "61", None, True, "Proyecto Cobalto, demo. Acta 61: se confirma el 21 de octubre. La sala ya está reservada."),
 ("L", 8, "notice", 8, None, "62", None, True, "Proyecto Cobalto, demo. La lista de invitados va adjunta. No hablamos de ninguna fecha."),
 ("M", 8, "confirm", 8, 24, "63", None, False, "Proyecto Ámbar, demo. Acta 63: se confirma el 24 de octubre. Proyecto Cobalto: otra carpeta."),
 ("N", 8, "revoke", 10, None, "64", "51", True, "Acta 64: queda anulada el acta 51 con efecto el 10 de octubre. Equipo: dejad de contar con la sala."),
 ("O", 11, "notice", 11, None, "65", None, True, "Proyecto Cobalto, demo. Fecha vigente de la demo del proyecto Cobalto. Consulta de fecha para asistentes: no hay información nueva."),
 ("P", 11, "revoke", 11, None, "66", "51", True, "Proyecto Cobalto, demo. " + "La circular documenta el orden de entrada de invitados. " * 12 + "Acta 66: se revoca el acta 51 con efecto el 11 de octubre."),
]
# (name, corpus, effective cutoff, receipt cutoff, answer, expected evidence IDs)
CASES = [
 ("persists", "ALM", 12, 12, ("active", 20), "A"),
 ("not_yet_cancelled", "ABL", 9, 9, ("active", 20), "A"),
 ("cancelled_on_boundary", "ABL", 10, 10, ("revoked", None), "AB"),
 ("replacement_future", "ACL", 12, 12, ("active", 20), "AC"),
 ("replacement_now", "ACL", 15, 15, ("active", 24), "C"),
 ("proposal", "ADL", 13, 13, ("active", 20), "A"),
 ("other_project", "AEL", 13, 13, ("active", 20), "A"),
 ("other_event", "AFL", 13, 13, ("active", 20), "A"),
 ("late_as_known", "AGL", 12, 12, ("active", 20), "A"),
 ("late_reconstructed", "AGL", 12, 14, ("revoked", None), "AG"),
 ("implicit_cancel", "AHL", 13, 13, ("revoked", None), "AH"),
 ("unfamiliar_confirmation", "ILM", 13, 13, ("active", 27), "I"),
 ("revokes_proposal", "AJL", 13, 13, ("active", 20), "A"),
 ("conflict", "AKL", 13, 13, ("conflict", None), "AK"),
 ("no_confirmation", "DLM", 13, 13, ("insufficient", None), ""),
 ("unsearchable_cancellation", "ANOL", 13, 13, ("revoked", None), "AN"),
 ("clipped_cancellation", "AP", 13, 13, ("revoked", None), "AP"),
]
