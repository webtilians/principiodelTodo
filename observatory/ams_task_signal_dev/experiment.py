from collections import Counter
import json
from fixture import bank
arms=('all','recent','lookups','hard','reserve')
def encoded(x):
 return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def choose(rows,hints,lookup,cutoff,budget,a):
 live={r['id']:r for r in rows if r['at']<cutoff}
 recent=sorted(live,key=lambda i:(-live[i]['at'],i))
 before={encoded(h):h for h in hints if h['at']<cutoff}
 versions={}
 for h in before.values():
  if a=='reserve' and not h['a']:continue
  if h['task'] in versions and versions[h['task']]['at']==h['at']:raise ValueError('conflicting same-time task updates')
  if h['task'] not in versions or versions[h['task']]['at']<h['at']:versions[h['task']]=h
 pending={(h['p'],h['f']) for h in versions.values() if h['s']=='open'}
 costs={i:len(encoded(r)) for i,r in live.items()}
 overhead=sum(map(len,before)) if a in ('hard','reserve') else 0
 chosen=set();picked=[];rows_bytes=0
 def add(i,cap):
  nonlocal rows_bytes
  if i not in chosen and rows_bytes+costs[i]<=cap:
   chosen.add(i);picked.append(i);rows_bytes+=costs[i]
 matches=[i for i in recent if (live[i]['project'],live[i]['field']) in pending]
 if a=='reserve':
  seen=set()
  for i in matches:
   scope=(live[i]['project'],live[i]['field'])
   if scope not in seen:
    seen.add(scope)
    add(i,min(budget*22//100,budget-overhead))
 elif a=='hard':
  for i in matches:add(i,budget-overhead)
 promoted=list(picked)
 hits=Counter(i for i,t in lookup if t<cutoff)
 for i in sorted(recent,key=lambda i:-hits[i]) if a=='lookups' else recent:
  add(i,sum(costs.values()) if a=='all' else budget-overhead)
 return dict(ids=sorted(chosen),total=rows_bytes+overhead,overhead=overhead,promoted=promoted)

trace=[]
for x in bank():
 rows,hints,lookup,cutoff=(x[k] for k in ('rows','hints','lookup','cutoff'))
 gold=[set(z) for z in x['future']]; use=set.union(*gold)
 costs={r['id']:len(encoded(r)) for r in rows}
 assert use<=costs.keys()
 row={k:x[k] for k in ('group','seed','future')}
 for cap in (60,80):
  budget=sum(costs.values())*cap//100
  outs={}
  for a in arms:
   r=choose(rows,hints,lookup,cutoff,budget,a)
   assert r==choose(rows[::-1],hints[::-1],lookup[::-1],cutoff,budget,a)
   assert r==choose(rows,[h for h in hints if h['at']<cutoff],[(i,t) for i,t in lookup if t<cutoff],cutoff,budget,a)
   assert a=='all' or r['total']<=budget
   ids=set(r['ids'])
   r.update(complete=[i for i,g in enumerate(gold) if g<=ids],useful=len(ids&use),
            irrelevant_bytes=sum(costs[i] for i in ids-use))
   outs[a]=r
  row[cap]=dict(budget=budget,use=len(use),results=outs)
 trace.append(row)
metrics={}
for cap in (60,80):
 t={}
 for r in trace:
  o=r[cap]['results']
  for a,s in o.items():
   for grp in ('all',r['group']):
    c=t.setdefault(grp,{k:Counter() for k in arms})[a]
    c.update(total_tasks=len(r['future']),complete=len(s['complete']),useful=s['useful'],expected=r[cap]['use'],
             bytes=s['total'],overhead=s['overhead'],irrelevant=s['irrelevant_bytes'],
             loss_recent=len(set(o['recent']['complete'])-set(s['complete'])),loss_lookups=len(set(o['lookups']['complete'])-set(s['complete'])))
 metrics[cap]=t
gates={}
for a in ('hard','reserve'):
 gates[a]=metrics[80]['all'][a]['complete']>max(metrics[80]['all'][k]['complete'] for k in ('recent','lookups')) and all(
  t['all'][a]['loss_'+k]==0 and all(g[a]['complete']>=g[k]['complete'] for n,g in t.items() if n!='all')
  for t in metrics.values() for k in ('recent','lookups'))
print(json.dumps(dict(metrics=metrics,gates=gates,trace=trace),ensure_ascii=False,separators=(',',':')))
