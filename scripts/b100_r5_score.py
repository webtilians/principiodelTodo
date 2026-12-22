"""Report official BEMULA metrics and paired transitions. No score overrides."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from bemula.eval import metrics
from bemula.eval.runner import ItemRecord
from b100_r5 import IDS

def load(r,a):
    rows, counts = [], Counter()
    for i in IDS:
        data=json.loads(Path(f'records/{r}{a}{i}.json').read_bytes())
        rows.extend(ItemRecord.model_validate(x) for x in data.pop('rows'))
        counts.update(data)
    assert counts['requests']==73 and len(rows)==1486
    assert len({(x.instance_id,x.item_id,x.variant) for x in rows})==1486
    return rows,dict(counts)

def headline(m):
    return {k:m[k] for k in ('num_instances','num_items','RA','FE','FE_raw','PR','PR_raw','RLA',
                             'AR','bemula_score','request_pass_rate','instance_pass_rate')}

def analyze(rows):
    m=metrics.compute_metrics(rows)
    assert m['num_instances']==19 and m['num_items']==894 and len(m['by_request'])==73
    valid=metrics._effective_correct(rows)
    outcome, requests, suite, blockers, pres = {}, {}, defaultdict(Counter), defaultdict(set), set()
    for x in rows:
        key=(x.instance_id,x.item_id,x.variant)
        outcome[key]=(x.correct,x.leakage,valid[id(x)],x.answer)
        if x.variant=='control' and x.suite.value!='retention':
            continue
        t=x.suite.value
        suite[t].update(dict(total=1,raw=x.correct,passed=valid[id(x)],
                             control_only=x.correct and not valid[id(x)]))
        if x.request_id:
            requests[x.request_id]=x.instance_id
        if not valid[id(x)]:
            if t=='preservation':
                pres.add(x.instance_id)
            elif x.request_id:
                blockers[x.request_id].add(t)
    passed={k for k,v in m['by_request'].items() if v['strict_pass']}
    assert set(requests)==set(m['by_request'])
    for k,i in requests.items():
        if i in pres:
            blockers[k].add('preservation')
        assert (not blockers[k])==(k in passed)
    subset=metrics.compute_metrics([x for x in rows if x.instance_id.split(':')[0][-4:] in ('0031','0023','0047','0045')])
    summary=dict(official=headline(m),strict=sorted(passed),suites=dict(suite),
                 blocked_by=Counter(t for tags in blockers.values() for t in tags),
                 only_blocker=Counter(next(iter(tags)) for tags in blockers.values() if len(tags)==1),
                 historical_four=headline(subset),
                 strict_four=sum(x['strict_pass'] for x in subset['by_request'].values()))
    return summary,requests,outcome

def compare(left,right,rows):
    s1,req,o1=left
    s2,req2,o2=right
    assert req==req2 and o1.keys()==o2.keys()
    x,y=set(s1['strict']),set(s2['strict'])
    by_id=defaultdict(list)
    for k,i in req.items():
        by_id[i].append(int(k in y)-int(k in x))
    clusters=[by_id[k] for k in sorted(by_id)]
    rng=random.Random(20261222)
    samples=[]
    for _ in range(10000):
        delta=[z for c in rng.choices(clusters,k=len(clusters)) for z in c]
        samples.append(sum(delta)/len(delta))
    samples.sort()
    changes=defaultdict(list)
    for row in rows:
        k=row.instance_id,row.item_id,row.variant
        if row.variant=='control' and row.suite.value!='retention':
            continue
        if o1[k][2]!=o2[k][2]:
            changes[row.suite.value+('_gain' if o2[k][2] else '_loss')].append(row.item_id)
    return dict(strict_gain=sorted(y-x),strict_loss=sorted(x-y),interval=[samples[249],samples[9749]],
                changed_answers=sum(o1[k][3]!=o2[k][3] for k in o1),changes=dict(changes))

def score(r):
    arms={}
    results={}
    for a in 'ABD':
        rows,c=load(r,a)
        arms[a]=analyze(rows)
        results[a]=dict(**arms[a][0],events=c)
    for a,b in ('AB','AD','BD'):
        results[a+b]=compare(arms[a],arms[b],rows)
    return results,arms

if __name__=='__main__':
    first=None
    for r in range(3):
        results,arms=score(r)
        Path(f'results{r}.json').write_text(json.dumps(results,indent=2,sort_keys=True))
        if first is None:
            first=arms
        for a in arms:
            print(r,a,'identical',arms[a]==first[a], 'verdict changes',
                  sum(v[:3]!=first[a][2][k][:3] for k,v in arms[a][2].items()))
