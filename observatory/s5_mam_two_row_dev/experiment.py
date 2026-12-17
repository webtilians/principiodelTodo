from collections import Counter
import json
from pathlib import Path

ARMS=('flat', 'diverse', 'guarded')
DAY=8

def valid_edge(row, older):
    return row[5]==older[0] and older[1]<row[1] and older[2]<=row[2]

def respond(group):
    retired={r[5] for r in group.values() if r[5] in group and valid_edge(r,group[r[5]])}
    reps={}
    for row in sorted(group.values(),key=lambda r:(-r[1],r[0])):
        if row[0] not in retired:
            reps.setdefault(row[4],row[0])
    cites=sorted(reps.values())
    packed=json.dumps([[i, group[i][4]] for i in cites],separators=(',',':'),ensure_ascii=False).encode()
    kind='missing' if not cites else 'answer' if len(cites)==1 else 'conflict'
    if len(cites)>2 or len(packed)>320:
        kind,cites='clarify',[]
    return [kind,cites],sorted(retired)

def run(case,reverse):
    invent=case['rows'][::-1] if reverse else case['rows']
    eligible={r[0]:r for r in invent if r[3]=='S' and r[1]<=DAY and r[2]<=DAY and r[6]}
    top={i:eligible[i] for i in case['rank'][:3] if i in eligible}
    newest=next(iter(sorted(top.values(),key=lambda r:(-r[1],r[0]))),None)
    pool=sorted((r for i,r in eligible.items() if i not in top),key=lambda r:(-r[1],r[0]))
    def diverse(rows):
        if not newest:
            return rows
        first=next((r for r in rows if r[4]!=newest[4]),None)
        return [first]+[r for r in rows if r!=first] if first else rows
    pointer=eligible.get(newest[5]) if newest else None
    reserve=(pointer and pointer[0] not in top and valid_edge(newest,pointer)
             and any(r[1]<newest[1] and r[4]!=newest[4] for r in top.values()))
    ranked={'flat':pool,'diverse':diverse(pool),
            'guarded':[pointer]+diverse([r for r in pool if r!=pointer]) if reserve else diverse(pool)}
    out={}
    for label,seq in ranked.items():
        add=seq[:2]
        group=top|{r[0]:r for r in add}
        decision,retired=respond(group)
        assert len(add)<=2 and all(i in eligible for i in decision[1])
        out[label]=dict(decision=decision,retrieved=[r[0] for r in add],retired=retired,
                        metadata_rows=len(invent),pool=len(pool))
    assert respond(eligible)[0]==case['gold'], (case['case'],respond(eligible),case['gold'])
    return out

bank=json.loads(Path(__file__).with_name('bank.json').read_text())
counts={a:Counter() for a in ARMS}
trace=[]
for case in bank:
    copies=[run(case,r) for r in (False,True)]
    assert copies[0]==copies[1]
    out=copies[0]
    for label,res in out.items():
        correct=res['decision']==case['gold']
        counts[label].update(dict(n=1,exact=correct,rows=len(res['retrieved']),metadata_rows=res['metadata_rows'],
                             conflicts=case['gold'][0]=='conflict',correct_conflict=case['gold'][0]=='conflict' and correct,
                             losses_flat=out['flat']['decision']==case['gold'] and not correct,
                             losses_diverse=out['diverse']['decision']==case['gold'] and not correct,
                             gains_flat=out['flat']['decision']!=case['gold'] and correct,
                             gains_diverse=out['diverse']['decision']!=case['gold'] and correct))
    trace.append(dict(case=case['case'],gold=case['gold'],arms=out))
g=counts['guarded']
promote=(g['losses_flat']==g['losses_diverse']==0 and g['gains_flat']>0 and g['gains_diverse']>0
         and g['correct_conflict']==g['conflicts'])
print(json.dumps(dict(unique=counts,physical_order_checks=2*len(bank),promote=promote,trace=trace),indent=2))
