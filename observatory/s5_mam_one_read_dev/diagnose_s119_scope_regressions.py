"""Reproduce S1.19 regressions from archived Luna results without inference.

Args: trial19-dual.zip trial19-contrast.zip modality.py mam_s113_en.txt
mam_s112_cases.py. Code pins: modality at 8fc2057, inherited fixtures at
e2e4b4b. This is diagnostic only; not a new policy or corrected replay.
"""
from pathlib import Path
import json
import re
import sys
import zipfile


def runs(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("s119.json"))


def losses(arms):
    c,m=(arms[a]["data"]["checks"] for a in ("C","M"))
    assert [r[:-1] for r in c] == [r[:-1] for r in m]
    return [x[:-1] for x,y in zip(c,m) if x[-1] and not y[-1]]


def main():
    duel, contrast, mod, en, cc = map(Path,sys.argv[1:])
    scope={}
    # Load pure classifier, no runtime dependency on the model.
    prefix=mod.read_text().split("class Modal")[0]
    exec(prefix.replace("from scripts.evidence import Canonical, guard, write_names",""),scope)
    classify=scope["classify"]
    exec(cc.read_text().replace("from scripts.mam_s111_cases import disputes",""),scope)
    studio=next(x for x in en.read_text().split("\n\n") if x.startswith("studio\n"))
    start=next(line.split(" ",2)[2] for line in studio.splitlines() if line.startswith("-A conflict "))
    contrasts=list(scope["contrasts"]())
    clauses=[contrasts[i][0][3] for i in [0,5]]
    assert classify(start)=="H" and classify(start.replace("no idea which stands","unresolved"))=="?"
    assert all(classify(line)=="R" and
               [classify(s) for s in re.split(r"\.\s+",line,1)]==["R","?"]
               for line in clauses)
    for _,arms in runs(duel):
        assert losses(arms)==[["en","studio",0,i] for i in range(2,7)]
        c,m=(arms[a]["data"]["groups"]["9"]["records"]["4"] for a in ("C","M"))
        assert c[2][1] is None and m[2][0] is None and m[2][1]==m[1][1]
    for _,arms in runs(contrast):
        assert losses(arms)==[[0,3],[5,3]]
        c,m=(arms[a]["data"]["records"] for a in ("C","M"))
        for i in ["0","5"]:
            assert c[i][3][1] is None and m[i][3][0] is None and m[i][3][1]["turn"]==3
    print(json.dumps({"dual":"H from no idea; bypass keeps previous proof",
                      "contrast":"R from unrelated clause; bypass selects disputed entity",
                      "rounds":3, "unique_failing_checks":7, "earliest_divergences":3}))


if __name__=="__main__":
    main()
