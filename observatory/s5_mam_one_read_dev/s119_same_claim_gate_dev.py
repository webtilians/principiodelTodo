"""MAM DEV differential guard: link modality to the same claim.

Reads pinned modality.py, mam_s113_en.txt and mam_s112_cases.py.
Uses their synthetic phrases only. Tests the gate for choosing an early
return; '?' delegates to Canonical, it does not prove its answer is right.
The subject labels are supplied. No inference and no change to #392.
"""
from pathlib import Path
import re
import sys


SENTENCES = re.compile(r"[.!?;]+\s*")
UNRESOLVED = re.compile(
    r"\b(?:no (?:idea|sé|sabemos)|sin saber|don't know|not sure|unclear|"
    r"neither (?:side|source)|which (?:one|version|source) (?:stands|is right))\b",
    re.I,
)

CASES = (
    ("El viaje está confirmado. El folleto vuelve a listar la cena en C.", "cena", "?"),
    ("Confirmaron el seguro. La reserva de cena se mantiene en disputa.", "cena", "X"),
    ("The flight is confirmed. The brochure again lists lunch at Pier.", "lunch", "?"),
    ("No idea which one is right for dinner. Both documents are on my desk.", "dinner", "?"),
    ("El folleto sitúa la cena en C. No sabemos cuál de las dos fuentes vale.", "cena", "?"),
    ("La organización confirma la cena en C. El taxi aún no.", "cena", "R"),
    ("The signed amendment confirms lunch at Pier; the train remains pending.", "lunch", "R"),
    ("Quizá la cena sea en C. Eso es solo un ejemplo.", "cena", "H"),
    ("Quiero pedir que la cena sea en C. Todavía no he llamado.", "cena", "I"),
    ("The two copies disagree about lunch; the flight is confirmed.", "lunch", "X"),
    ("La cena no está confirmada.", "cena", "?"),
    ("Me dicen que está confirmado. La cena es lo que quiero resolver.", "cena", "?"),
    ("Perhaps lunch could be at Pier. The committee confirms lunch at Dock.", "lunch", "?"),
    ("La cena en C queda confirmada, ¿no?", "cena", "?"),
    ("La cena está confirmada en C. La documentación de la cena discrepa.", "cena", "?"),
    ("The dinner is confirmed at Dock. The receipts disagree about lunch.", "dinner", "R"),
    ("El café está confirmado. Quizá la cena pueda ser en Port.", "cena", "H"),
    ("The latest bulletin confirms lunch at Pier, while the taxi is pending.", "lunch", "?"),
)


def scoped(classify, text, topic):
    # Deliberately conservative: preserve the existing classifier inside each
    # clause with explicit subject; no anaphora or same-clause attachment.
    if UNRESOLVED.search(text):
        return "?"
    target = re.compile(r"\b"+re.escape(topic)+r"\b",re.I)
    parts = [c.strip() for c in SENTENCES.split(text) if c.strip()]
    votes = set()
    for c in parts:
        if target.search(c):
            vote = classify(c)
            if vote=="R" and ("?" in text or "¿" in c):
                continue
            if vote!="?":
                votes.add(vote)
    return next(iter(votes)) if len(votes)==1 else "?"


def main():
    mod,en,cc=map(Path,sys.argv[1:])
    scope={}
    exec(mod.read_text().split("class Modal")[0].replace(
        "from scripts.evidence import Canonical, guard, write_names",""),scope)
    exec(cc.read_text().replace("from scripts.mam_s111_cases import disputes",""),scope)
    classify=scope["classify"]
    studio=next(x for x in en.read_text().split("\n\n") if x.startswith("studio\n"))
    start=next(line.split(" ",2)[2] for line in studio.splitlines() if line.startswith("-A conflict "))
    contrasts=list(scope["contrasts"]())
    archival=[(start,"styling","?"),
              (contrasts[0][0][3],"desayuno","?"), (contrasts[5][0][3],"traducción","?")]
    for title, cases in (("archival",archival),("fictitious",CASES)):
        b=c=gain=loss=0
        for i,(text,topic,want) in enumerate(cases):
            before=classify(text)
            after=scoped(classify,text,topic)
            b+=before==want
            c+=after==want
            gain+=before!=want and after==want
            loss+=before==want and after!=want
            if after!=want: print("miss",title,i,want,before,after)
        print(title,len(cases),"base/scoped",b,c,"gains/losses",gain,loss)
        if title=="archival":
            assert (b,c)==(0,3)


if __name__=="__main__":
    main()
