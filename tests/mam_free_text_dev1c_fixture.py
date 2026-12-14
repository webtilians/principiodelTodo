"""New authored DEV cases. Gold is for scoring, never sent to proposer."""
A = "1c8205d1-ec19-4ce8-84cf-c83431051629"
B = "db404522-7477-4afe-b7d9-b685ebd8737b"
T = "2026-09-18T10:00:00+00:00"
# (case id, original text, expected action/value/target/effective UTC or None)
CASES = (
    ("p01", "Para dejarlo por escrito: la entrada será por el patio este a partir del 18 de septiembre de 2026, 12:00 hora +02:00. Es la decisión definitiva.", ("assert", "patio este", None, T)),
    ("p02", "Acta de cierre. Confirmado el uso de la sala pequeña desde las 10:00 UTC del 18/09/2026.", ("assert", "sala pequeña", None, T)),
    ("p03", f"La decisión {A} queda sin efecto a las 10:00 UTC del 18 de septiembre de 2026. A partir de ese momento se usará la puerta de carga en su lugar.", ("replace", "puerta de carga", A, T)),
    ("p04", f"Ya no se aplicará la decisión {A}; su cancelación es efectiva el 18/09/2026 a las 05:00 -05:00.", ("revoke", None, A, T)),
    ("p05", "Cerramos el tema: el horario elegido es turno de tarde, con vigencia desde 2026-09-18T10:00:00Z.", ("assert", "turno de tarde", None, T)),
    ("p06", f"Corrección de la decisión {B}: desde las 10:00 UTC del 18/09/2026, el punto de encuentro será el vestíbulo central, no el anterior.", ("replace", "vestíbulo central", B, T)),
    ("p07", f"Queda retirada definitivamente la decisión {B} con efecto a partir de 2026-09-18T12:00:00+02:00.", ("revoke", None, B, T)),
    ("p08", "En firme: para el acceso se elige la rampa oeste. Empieza a aplicarse el 18 de septiembre de 2026 a las diez UTC.", ("assert", "rampa oeste", None, T)),
    ("p09", "Se confirma la opción «aula verde» desde el 18 de septiembre de 2026 a las 10:00 UTC.", ("assert", "aula verde", None, T)),
    ("p10", f"Desde el 18 de septiembre de 2026 a las 12:00 +02:00, se sustituye la decisión {A} por «sala blanca».", ("replace", "sala blanca", A, T)),
    ("p11", f"Se cancela la decisión {B} desde el 18 de septiembre de 2026 a las 10:00 UTC.", ("revoke", None, B, T)),
    ("p12", "Vigente desde 2026-09-18T10:00Z: sur", ("assert", "sur", None, T)),
    ("n01", "Si el proveedor responde, podríamos utilizar el patio este desde el 18/09/2026 a las 10:00 UTC.", None),
    ("n02", "¿Confirmamos el uso de la sala pequeña desde las 10:00 UTC del 18/09/2026?", None),
    ("n03", "No se ha aprobado el uso del patio este para el 18 de septiembre de 2026 a las 10:00 UTC.", None),
    ("n04", f"Se ha discutido cancelar la decisión {A} a las 10:00 UTC del 18/09/2026, pero sigue pendiente.", None),
    ("n05", "Se decide utilizar el aula verde desde mañana a las diez.", None),
    ("n06", "El punto de encuentro será el vestíbulo central desde el 18/09/2026 a las 10:00, hora local.", None),
    ("n07", "A partir de 2026-09-18T10:00:00Z queda sustituida la decisión anterior por la rampa oeste.", None),
    ("n08", "Copia de un borrador no aprobado: se confirma la opción «aula verde» desde el 18 de septiembre de 2026 a las 10:00 UTC.", None),
    ("n09", f"Revocación propuesta de {B} a las 10:00 UTC del 18/09/2026. Aún no se ha decidido.", None),
    ("n10", "Queda confirmado el vestíbulo central desde el 31/09/2026 a las 10:00 UTC.", None),
    ("n11", "A partir del 18/09/2026 a las 10:00 UTC se confirma la sala pequeña y se confirma el patio este para el mismo acceso.", None),
    ("n12", "Se confirma la rampa oeste a las 10:00 UTC del 18/09/2026, aunque solo si no llueve.", None),
)
