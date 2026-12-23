"""Audit stored MAM-S1.19 result checks, not a new inference or prompt replay.

Pass a directory containing trial19-<panel>.zip (run 50429170059) and
the frozen acts.py as the second argument. No filesystem extraction.
"""
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile


PANELS = ("acts","raw","dispute","fresh","scope","dialogue","probe","dual",
          "restored","interruption","old","contrast","new","single","multi","overlap")


def cases(path):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id=="ROWS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("ROWS not found")


def checkmap(arm):
    checks = arm["data"]["checks"]
    pairs = [(json.dumps(x[:-1],separators=(",",":")),x[-1]) for x in checks]
    assert all(type(v) is bool for _,v in pairs)
    out = dict(pairs)
    assert len(out) == len(pairs)
    return out


def audit(folder, rows):
    assert len(rows)==16
    stats = [{x:Counter() for x in ("prior","new")} for _ in range(3)]
    acts_errors = [Counter() for _ in range(3)]
    loss_panels = Counter()
    for panel in PANELS:
        with zipfile.ZipFile(folder/f"trial19-{panel}.zip") as z:
            assert z.namelist()==["s119.json"]
            rounds = json.loads(z.read("s119.json"))
        assert len(rounds)==3
        for trial,(_trace,arms) in enumerate(rounds):
            assert set(arms)=={"D","C","M"}
            by = {a:checkmap(arm) for a,arm in arms.items()}
            d,c,m = (by[a] for a in ("D","C","M"))
            assert d.keys()==c.keys()==m.keys()
            s = stats[trial]["new" if panel=="acts" else "prior"]
            s["size"] += len(m)
            for a,x in by.items():
                s[a]+=sum(x.values())
            for key,ok in m.items():
                for a,base in (("D",d),("C",c)):
                    s["gain"+a] += ok and not base[key]
                    s["loss"+a] += not ok and base[key]
                    if not ok and base[key]:
                        loss_panels[panel,a] += 1
                if panel=="acts" and not ok:
                    i,j=json.loads(key)
                    acts_errors[trial]["initial" if not j else rows[i][-1][j-1][0]]+=1
    assert all(s["prior"]["size"]==1366 and s["new"]["size"]==112 for s in stats)
    return {"by_round":stats,"acts_state_errors":acts_errors,
            "losses_by_panel":{"/".join(k):v for k,v in sorted(loss_panels.items())},
            "zero_loss_gate":all(s[g]["lossD"]==s[g]["lossC"]==0
                                 for s in stats for g in ("prior","new"))}


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),cases(Path(sys.argv[2]))),indent=2))
