"""DEV labels frozen before extractor; synthetic, not independent evidence."""
TARGET = "45fe38c9-fc2c-4c18-b357-c71c8690d9b2"
OTHER = "b1111111-2222-4333-8444-555555555555"
DATE = "2 de abril de 2026 a las 10:00 UTC"
# Tuple: action, value, target, effective ISO in UTC; None = reject.
T = "2026-04-02T10:00:00+00:00"
CASES = (
    (f"A partir del {DATE}, queda confirmada la opción «puerta norte».", ("assert", "puerta norte", None, T)),
    (f"Se confirma la opción «sala principal» desde el {DATE}.", ("assert", "sala principal", None, T)),
    (f"Desde el {DATE}, se sustituye la decisión {TARGET} por «puerta sur».", ("replace", "puerta sur", TARGET, T)),
    (f"Se reemplaza la decisión {TARGET} por «entrada lateral» desde el {DATE}.", ("replace", "entrada lateral", TARGET, T)),
    (f"A partir del {DATE}, queda revocada la decisión {TARGET}.", ("revoke", None, TARGET, T)),
    (f"Se cancela la decisión {TARGET} desde el {DATE}.", ("revoke", None, TARGET, T)),
    ("Desde el 2 de abril de 2026 a las 12:00 +02:00, se confirma la opción «sala azul».", ("assert", "sala azul", None, T)),
    ("Queda confirmada la opción «área 3» desde el 2 de abril de 2026 a las 05:00 -05:00", ("assert", "área 3", None, T)),
    (f"No se confirma la opción «puerta norte» desde el {DATE}.", None),
    (f"Se confirma la opción «puerta norte» desde el {DATE}, si llega el permiso.", None),
    (f"Se propone confirmar la opción «puerta norte» desde el {DATE}.", None),
    (f"Ana dijo que se confirma la opción «puerta norte» desde el {DATE}.", None),
    (f"Desde el {DATE}, se sustituye la decisión anterior por «puerta sur».", None),
    (f"Se cancela la decisión {TARGET} desde el {DATE}, salvo excepción.", None),
    ("Se confirma la opción «puerta norte» desde mañana a las diez.", None),
    ("Desde el 31 de febrero de 2026 a las 10:00 UTC, se confirma la opción «sala azul».", None),
    ("Desde el 2 de abril de 2026 a las 10:00, se confirma la opción «sala azul».", None),
    (f"Se confirma la opción «puerta norte» desde el {DATE}. Después se revoca.", None),
    (f"«Se confirma la opción «puerta norte» desde el {DATE}»", None),
    ("Desde el 2 de abril de 2026 a las 12:00 +01:99, se confirma la opción «sala azul».", None),
    (f"Se confirma la opción «puerta norte si llueve» desde el {DATE}.", None),
    (f"¿Se cancela la decisión {TARGET} desde el {DATE}?", None),
)
