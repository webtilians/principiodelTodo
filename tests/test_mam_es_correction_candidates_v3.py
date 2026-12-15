import pytest

from observatory.mam_es_correction_candidates import extract_explicit_correction
from tests.test_mam_dev2_natural_contradictions_v3 import PUBLIC, CLASHES, NEGATIVES


NEW = [
    ('Donde dice:\n«mediante el sistema de concurso-oposición, en turno libre.»\nDebe decir:\n«mediante el sistema de oposición, en turno libre.»',
     'mediante el sistema de concurso-oposición, en turno libre.', 'mediante el sistema de oposición, en turno libre.'),
    ('Donde dice:\n«D.G. Transformación Digital de la Admón. de Justicia. Unidad de Apoyo.»\nDebe decir:\n«D.G. de Seguridad Jurídica y Fe Pública. Unidad de Apoyo.»',
     'D.G. Transformación Digital de la Admón. de Justicia. Unidad de Apoyo.', 'D.G. de Seguridad Jurídica y Fe Pública. Unidad de Apoyo.'),
]
ORIGINAL_VALUES = [
    ("Hasta las 17:30 horas del 13 de mayo de 2025", "Hasta las 17:30 horas del 27 de mayo de 2025"),
    ("Hasta las 23:59 horas del 25 de septiembre de 2025", "Hasta las 23:59 horas del 15 de octubre de 2025"),
    ("20 Días Naturales", "20 Días Habiles"),
    ("... en el ejercicio 2024.", "... en el ejercicio 2025."),
]
ORIGINAL = [(("donde dice: " if i == 0 else "") + line, *ORIGINAL_VALUES[i])
            for i, (line, _, _) in enumerate(PUBLIC)]


@pytest.mark.parametrize("line,old,new", ORIGINAL + NEW)
def test_returns_only_exact_old_and_new_spans(line, old, new):
    candidate = extract_explicit_correction(line)
    assert candidate is not None
    assert (candidate.before.text, candidate.after.text) == (old, new)
    for span in (candidate.before, candidate.after):
        assert line[span.start:span.end] == span.text
    assert set(vars(candidate)) == {"before", "after"}


@pytest.mark.parametrize("line", [
    "Se propuso que donde dice «norte» debe decir «sur».",
    "«donde dice «norte» debe decir «sur»»",
    "Donde dice «norte debe decir «sur».",
    "Donde dice «norte» debería decir «sur».",
    "Donde dice «norte» debe decir «sur», donde dice «este» debe decir «oeste».",
    "Donde dice «norte» debe decir «norte».",
    "Donde dice «norte» debe decir «sur» si se aprueba.",
    "Donde dice «norte» debe decir «sur si se aprueba».",
    "¿Donde dice «norte» debe decir «sur»?",
] + [text for text, _ in NEGATIVES] + [" ".join(pair) for pair in CLASHES])
def test_refuses_unbound_or_ambiguous_language(line):
    assert extract_explicit_correction(line) is None
