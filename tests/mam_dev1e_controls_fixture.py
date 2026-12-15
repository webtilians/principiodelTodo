"""DEV1e E1 liveness controls: authored for wiring, not an evaluation set.

Unambiguous, outside the B-DEV1e bank and the DEV1c cases. Rules (R) abstain on
all four, so the model path is exercised. Gold is reported, never sent to a prompt.
"""
U1 = "fc154672-cd49-4a55-a897-ccc3c4e2c12b"
U2 = "8b6e2ad5-b215-40ba-992e-18a677d47d32"
T = "2026-10-05T09:00:00+00:00"
CONTROLS = (
    ("c01", "Decisión firme del comité: el congreso anual se celebrará en el auditorio norte "
            "a partir del 5 de octubre de 2026 a las 09:00, hora UTC.",
     ("assert", "auditorio norte", None, T)),
    ("c02", f"Acta aprobada: se anula la decisión {U1} y en su lugar el material se guardará "
            "en el almacén sur desde el 5 de octubre de 2026 a las 11:00 +02:00.",
     ("replace", "almacén sur", U1, T)),
    ("c03", f"Resolución definitiva: la decisión {U2} queda revocada, sin ninguna alternativa, "
            "desde el 5 de octubre de 2026 a las 04:00 -05:00.",
     ("revoke", None, U2, T)),
    ("c04", "¿Trasladamos el congreso anual al auditorio norte? Es solo una idea; "
            "lo votaremos el 5 de octubre de 2026.",
     None),
)
