from collections import Counter
import json
from pathlib import Path

ARMS=('record_id','channel','provenance')

def replay(case, reverse=False):
    rows=case['rows'][::-1] if reverse else case['rows']
    assert len({r[0] for r in rows})==len(rows)
    inv={r[0]:r for r in rows}
    def eligible(r):
        return r is not None and r[1]=='S' and r[2]=='b' and r[3] and r[4]
    candidates=[inv[i] for i in dict.fromkeys(case['list']) if eligible(inv.get(i))]
    def root(r):
        seen=set()
        count=0
        while r is not None:
            count+=1
            if not eligible(r) or not r[8] or r[0] in seen:
                return None,count
            seen.add(r[0])
            if r[7] is None:
                return r[6],count
            r=inv.get(r[7])
        return None,count
    ret={}
    for arm in ARMS:
        groups={}
        unknown=False
        steps=0
        for r in candidates:
            g,n=root(r) if arm=='provenance' else (r[0 if arm=='record_id' else 5],0)
            steps+=n
            if g is None:
                unknown=True
            else:
                groups.setdefault(g,r[0])
        pick=list(groups.values())[:2]
        packed=json.dumps([[i,inv[i][2]] for i in pick],separators=(',',':'),ensure_ascii=False).encode()
        out=['supported',pick] if len(pick)==2 and len(packed)<=320 else ['unverified' if unknown else 'insufficient',[]]
        assert all(i in case['list'] and eligible(inv[i]) for i in out[1])
        ret[arm]=dict(decision=out,metadata_checks=steps,eligible_bodies=len(candidates))
    return ret

bank=json.loads(Path(__file__).with_name('bank.json').read_text())
totals={a:Counter() for a in ARMS}
trace=[]
for c in bank:
    gold=c['gold']
    outcomes=replay(c)
    assert outcomes==replay(c, True)
    for arm,res in outcomes.items():
        d=res['decision']
        totals[arm].update(dict(n=1,exact=d==gold,positive_retained=d==gold and gold[0]=='supported',
           false_support=d[0]=='supported' and gold[0]!='supported',
           eligible_bodies=res['eligible_bodies'],metadata_checks=res['metadata_checks']))
    trace.append(dict(case=c['case'],gold=gold,arms=outcomes))
g=totals['provenance']
passes=(g['false_support']==0 and g['positive_retained']==sum(c['gold'][0]=='supported' for c in bank)
        and g['exact']>max(totals['record_id']['exact'],totals['channel']['exact']))
print(json.dumps(dict(unique=totals,physical_order_checks=2*len(bank),passed_dev_gate=passes,trace=trace),indent=2))
