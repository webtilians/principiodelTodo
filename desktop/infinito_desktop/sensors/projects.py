"""The person's rules for the projects sensor: «a title that contains principiodelTodo is INFINITO».

The title of the window in front is read on the PC, once a minute while it is in use, compared with these rules and
forgotten at once: it is never kept, logged or sent. Only the label of the first rule it matches is kept for the
episode; a title that matches none is not recorded at all. A label is a project's name, as the server takes it
(src/infinito3/remote_device_pc.py, read_label): up to 4 words and 40 characters of letters, digits and - _ . & +.
"""
from typing import List, Optional, Tuple

MAX_RULES = 50
MAX_TEXT = 80
ARROWS = ("→", "->", "=")


def read_label(value) -> Tuple[bool, Optional[str]]:
    from infinito3.remote_device_pc import read_label as servers

    return servers(value)


def parse(text: str) -> Tuple[List[dict], List[str]]:
    """The rules written one a line as «text → Label» (or -> or =), and what is wrong with the lines that are not one."""
    rules, wrong = [], []
    for number, line in enumerate((text or "").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        arrow = next((arrow for arrow in ARROWS if arrow in line), None)
        if arrow is None:
            wrong.append(f"Línea {number}: falta «→» entre el texto del título y el proyecto.")
            continue
        contains, label = (part.strip() for part in line.split(arrow, 1))
        good, label = read_label(label)
        if not contains or len(contains) > MAX_TEXT:
            wrong.append(f"Línea {number}: el texto del título tiene de 1 a {MAX_TEXT} caracteres.")
        elif not good or label is None:
            wrong.append(f"Línea {number}: el proyecto es un nombre de hasta 4 palabras y 40 caracteres (letras, "
                         "dígitos y - _ . & +).")
        else:
            rules.append({"contains": contains, "label": label})
    if len(rules) > MAX_RULES:
        wrong.append(f"Como mucho {MAX_RULES} reglas.")
        rules = rules[:MAX_RULES]
    return rules, wrong


def written(rules: List[dict]) -> str:
    return "\n".join(f"{rule['contains']} → {rule['label']}" for rule in rules)


def label_for(title: Optional[str], rules: List[dict]) -> Optional[str]:
    """The label of the first rule the title matches (without minding capitals), or None."""
    if not title:
        return None
    folded = title.casefold()
    for rule in rules:
        if str(rule.get("contains", "")).casefold() in folded and rule.get("contains"):
            return rule.get("label")
    return None
