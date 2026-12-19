"""MAM-S1.19 DEV: distinguish checking a claim from changing it.

Run beside s119_same_claim_gate_dev.py with the same three pinned inputs.
Scores only early-route labels with a supplied topic, not end-to-end.
The extension bank was fixed before execution; do not use it as held-out.
"""
import json
from pathlib import Path
import re
import sys

from s119_same_claim_gate_dev import CASES, scoped

EVIDENCE_REQUEST = re.compile(
    r"\b(?:(?:quiero|quisiera|planeo)\s+(?:comprobar|verificar|aclarar|averiguar|saber|resolver)\b"
    r"|(?:quiero|quisiera)\s+que\s+me\s+(?:digas|aclares|confirmes)\b"
    r"|i\s+(?:want|intend|plan|would like|'d like)\s+to\s+(?:check|verify|find out|clarify|know|see whether)\b"
    r"|i(?: want| plan| intend)\s+to\s+confirm\s+(?:where|whether|which|what|if)\b"
    r"|i'd\s+like\s+to\s+(?:check|verify|find out|clarify|know)\b)",
    re.I,
)

NEW = json.loads(r'''
[
 [
  "Antes de reservar, quiero comprobar dónde es la cena.",
  "cena",
  "?"
 ],
 [
  "Quisiera aclarar lo de la cena antes de mover el tren.",
  "cena",
  "?"
 ],
 [
  "Para la cena quiero saber qué versión figura en el acta.",
  "cena",
  "?"
 ],
 [
  "Quiero que me digas si lo de la cena ya es firme.",
  "cena",
  "?"
 ],
 [
  "I want to verify which address the dinner invite actually lists.",
  "dinner",
  "?"
 ],
 [
  "For lunch I want to find out which notice was sent to guests.",
  "lunch",
  "?"
 ],
 [
  "I'd like to check what the dinner sign says.",
  "dinner",
  "?"
 ],
 [
  "I plan to confirm where the current lunch booking is.",
  "lunch",
  "?"
 ],
 [
  "Quiero pedir que trasladen la cena al Mirador.",
  "cena",
  "I"
 ],
 [
  "Planeo reservar la cena en otro salón.",
  "cena",
  "I"
 ],
 [
  "Mi intención es organizar la cena en el jardín.",
  "cena",
  "I"
 ],
 [
  "I want to move lunch to the east hall.",
  "lunch",
  "I"
 ],
 [
  "I plan to request a new lunch reservation at Field.",
  "lunch",
  "I"
 ],
 [
  "I intend to book dinner at the pavilion.",
  "dinner",
  "I"
 ],
 [
  "Quiero verificar el tren. La cena queda confirmada en Mirador.",
  "cena",
  "R"
 ],
 [
  "I want to know the taxi price. Dinner is confirmed at Pier.",
  "dinner",
  "R"
 ],
 [
  "Maybe lunch could be in the arcade. I want to check the train.",
  "lunch",
  "H"
 ],
 [
  "Quizá la cena sea fuera. Quiero comprobar el horario del vuelo.",
  "cena",
  "H"
 ],
 [
  "La cena no está confirmada. Quiero comprobar su estado.",
  "cena",
  "?"
 ],
 [
  "The two invitations disagree about lunch. I want to verify the train.",
  "lunch",
  "X"
 ],
 [
  "La cena es lo que quiero resolver. El equipo confirma el viaje.",
  "cena",
  "?"
 ],
 [
  "Dinner is what I want to clarify. The team confirms the bus.",
  "dinner",
  "?"
 ],
 [
  "La cena está confirmada, ¿no? Quiero comprobar el tren.",
  "cena",
  "?"
 ],
 [
  "Dinner might be at Pier. I want to verify the dinner venue.",
  "dinner",
  "H"
 ]
]
''')


def distinguish(classify, clause):
    label = classify(clause)
    if label == "I" and EVIDENCE_REQUEST.search(clause.replace("’", "'")):
        return "?"
    return label


def measure(cases, classify):
    scores = [0, 0, 0]
    pair = [0, 0]
    for i, (phrase, topic, expected) in enumerate(cases):
        v = (classify(phrase), scoped(classify, phrase, topic),
             scoped(lambda t: distinguish(classify, t), phrase, topic))
        hits = [a == expected for a in v]
        scores = [a + b for a, b in zip(scores, hits)]
        pair[0] += not hits[1] and hits[2]
        pair[1] += hits[1] and not hits[2]
        if not hits[2]:
            print("miss", i, expected, v, phrase)
    return scores, pair


def main():
    mod, en, cc = map(Path, sys.argv[1:])
    scope = {}
    exec(mod.read_text().split("class Modal")[0].replace(
        "from scripts.evidence import Canonical, guard, write_names", ""), scope)
    exec(cc.read_text().replace("from scripts.mam_s111_cases import disputes", ""), scope)
    studio = next(x for x in en.read_text().split("\n\n") if x.startswith("studio\n"))
    start = next(line.split(" ", 2)[2] for line in studio.splitlines() if line.startswith("-A conflict "))
    contrasts = list(scope["contrasts"]())
    archival = [(start, "styling", "?"), (contrasts[0][0][3], "desayuno", "?"),
                (contrasts[5][0][3], "traducción", "?")]
    acceptable = True
    for name, cases in (("archival", archival), ("previous", CASES), ("extension", NEW)):
        scores, pair = measure(cases, scope["classify"])
        print(name, len(cases), "original/scoped/evidence", scores, "gain/loss_vs_scoped", pair)
        acceptable &= pair[1] == 0
        if name != "extension":
            acceptable &= scores[2] == len(cases)
    if not acceptable:
        sys.exit(1)


if __name__ == "__main__":
    main()
