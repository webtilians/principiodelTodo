import json
from pathlib import Path
from collections import Counter

ARMS=('none','flat','linked')

def run(case, arm, reverse):
    data = case['rows'][::-1] if reverse else case['rows']
    def visible(r):
        return r[2]=='S' and r[1]<=case['day'] and bool(r[5])
    scoped = {r[0]:r for r in data if visible(r)}
    start = [scoped[i] for i in case['rank'][:3] if i in scoped]
    ids = {r[0] for r in start}
    reads = 0
    recovered = None
    if arm != 'none':
        reads += 1
        wanted = next((r[4] for r in start if r[4] and r[4] not in ids),None)
        if arm=='linked' and wanted:
            row=scoped.get(wanted)
            if row and any(r[4]==wanted and r[1]>row[1] for r in start):
                recovered=row
        else:
            recovered=next((r for r in sorted(scoped.values(),key=lambda r:(-r[1],r[0])) if r[0] not in ids),None)
    candidates = {r[0]:r for r in start+([recovered] if recovered else [])}
    retired = {r[4] for r in candidates.values() if r[4] in candidates and candidates[r[4]][1]<r[1]}
    rep={}
    for r in sorted(candidates.values(),key=lambda r:(-r[1],r[0])):
        if r[0] not in retired:
            rep.setdefault(r[3],r[0])
    picks=sorted(rep.values())
    packed=json.dumps([[i,candidates[i][3]] for i in picks],ensure_ascii=False,separators=(',',':')).encode()
    kind='missing' if not picks else 'answer' if len(picks)==1 else 'conflict'
    if len(picks)>2 or len(packed)>320:
        kind,picks='clarify',[]
    assert all(visible(candidates[i]) for i in picks)
    return dict(result=[kind,picks],reads=reads,initial=sorted(ids),extra=recovered[0] if recovered else None)

bank=json.loads(Path(__file__).with_name('bank.json').read_text())
counts={a:Counter() for a in ARMS}
trace=[]
for c in bank:
    copies=[]
    for rev in (False,True):
        outcomes={a:run(c,a,rev) for a in ARMS}
        gold=c['gold']
        for a,out in outcomes.items():
            exact=out['result']==gold
            counts[a].update(dict(n=1,exact=exact,reads=out['reads'],
                 flat_losses=outcomes['flat']['result']==gold and not exact,
                 flat_gains=outcomes['flat']['result']!=gold and exact,
                 conflict_correct=gold[0]=='conflict' and exact,
                 conflict_n=gold[0]=='conflict'))
        copies.append(outcomes)
    assert copies[0]==copies[1]
    trace.append(dict(case=c['case'],gold=c['gold'],arms=copies[0]))
r=counts['linked']
passed=r['flat_losses']==0 and r['flat_gains']>0 and r['conflict_correct']==r['conflict_n']
print(json.dumps(dict(counts=counts,promote=passed,trace=trace),indent=2))
