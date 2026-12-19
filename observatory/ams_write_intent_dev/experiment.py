from collections import Counter
import json,tempfile
from pathlib import Path
from src.infinito3.memory import RuleBasedMemoryGate
from src.infinito3.mcp_server import AgentMemory
from fixture import bank
arms=('all','recent','gate','label','consent')
def enc(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def real_admissions(bank):
 out={}
 with tempfile.TemporaryDirectory() as work:
  for x in bank:
   key=(x['scenario'],x['seed'])
   mm=AgentMemory(str(Path(work)/f'{key[0]}-{key[1]}.db'))
   local={}
   try:
    for r in x['rows']:
     result=mm.remember(r['text'],kind=r['kind'],project='Radio Lumbre',source=r['source'],date="2026-03-10")
     assert result.startswith('Remembered as ')
     rid=result.split()[2].rstrip('.')
     got=json.loads(mm.get_memory(rid))
     assert got['found'] and got['memory']['source']==r['source']
     data=got['memory'];del data['id']
     local[r['id']]={'id':r['id'],'at':r['at'],'pinned':r['pinned'],**data}
   finally:mm.close()
   assert len({d['content'] for d in local.values()})==len(local)
   out[key]=local
 return out
def replay(all_banks,from_mcp,reverse):
 trace={}
 for x in reversed(all_banks) if reverse else all_banks:
  key=(x['scenario'],x['seed']); rows=from_mcp[key]
  order=list(rows)
  if reverse:order.reverse()
  recent=sorted(order,key=lambda i:(-rows[i]['at'],i))
  costs={i:len(enc(r)) for i,r in rows.items()}
  prior={i for i in rows if rows[i]['pinned']}
  meta={i for i in rows if rows[i]['source']=='solicitud del usuario'}
  noisy=set(rows)-set.union(*(set(a) for a in x['future']))
  gold=[set(a) for a in x['future']]
  trace[key]=dict(scenario=key[0],seed=key[1])
  g=RuleBasedMemoryGate()
  for p in (60,80):
   cap=sum(costs.values())*p//100
   o={}
   for a in arms:
    forced=prior if a=='consent' else meta if a=='label' else set()
    order=sorted(recent,key=lambda i:-g.evaluate(rows[i]['content']).importance) if a=='gate' else sorted(recent,key=lambda i:i not in forced)
    picked=set();bytes_used=0
    overflow=a=='consent' and sum(costs[i] for i in prior)>cap
    if not overflow:
     for i in order:
      if a=='all' or bytes_used+costs[i]<=cap:
       picked.add(i);bytes_used+=costs[i]
    if a=='consent' and not overflow:assert prior<=picked
    o[a]=dict(bytes=bytes_used,picked=sorted(picked),overflow=overflow,missing_pins=sorted(prior-picked) if not overflow else None,
     unasked_pins=len(picked&prior&noisy),
     misleading=len(forced&picked-prior),
     completed=[j for j,task in enumerate(gold) if task<=picked] if not overflow else None,
     useful=len(picked-noisy),useful_total=len(rows)-len(noisy),requested=len(prior),tasks=len(gold))
   trace[key][str(p)]=o
 return trace
b=list(bank())
m=real_admissions(b)
t=replay(b,m,False)
assert t==replay(b,m,True)
result={}
for p in (60,80):
 c={}
 for row in t.values():
  o=row[str(p)]
  for a,r in o.items():
   for grp in ('all',row['scenario']):
    acc=c.setdefault(grp,{x:Counter() for x in arms})[a]
    acc.update(banks=1,overflow=int(r['overflow']),requested=r['requested'],tasks=r['tasks'])
    if r['overflow']:continue
    acc.update(feasible_banks=1,feasible_tasks=r['tasks'],complete=len(r['completed']),useful=r['useful'],
       missing_pins=len(r['missing_pins']),nonfuture_pins=r['unasked_pins'],falsely_prioritized=r['misleading'],
       loss_recent=len(set(o['recent']['completed'])-set(r['completed'])),
       loss_gate=len(set(o['gate']['completed'])-set(r['completed'])))
 result[p]=c
print(json.dumps(dict(metrics=result,trace=list(t.values())),ensure_ascii=False,separators=(',',':'),sort_keys=True))
