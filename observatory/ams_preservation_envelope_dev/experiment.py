from collections import Counter
import json,sys
from pathlib import Path
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent.parent/'ams_task_signal_dev'
sys.path.insert(0,str(src))
from fixture import bank
base=json.loads((src/'result.json').read_text())
origin={(r['group'],r['seed']):r for r in base['trace']}

def encoded(x):
 return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()

def by_scope(rows,hints,cutoff):
 latest={}
 for h in hints:
  if h['at']>=cutoff or not h['a']:continue
  t=h['task']
  if t not in latest or latest[t]['at']<h['at']:latest[t]=h
 pending={(h['p'],h['f']) for h in latest.values() if h['s']=='open'}
 return [r['id'] for r in sorted(rows,key=lambda r:(-r['at'],r['id'])) if (r['project'],r['field']) in pending]

def replay(x,reverse):
 r=origin[x['group'],x['seed']]
 rows=x['rows'][::-1] if reverse else x['rows']
 hints=x['hints'][::-1] if reverse else x['hints']
 assert all(z['at']<x['cutoff'] for z in rows)
 sizes={z['id']:len(encoded(z)) for z in rows}
 ids=sorted(sizes)
 def bit(need):
  return sum(1<<j for j,i in enumerate(ids) if i in need)
 size=[0]*(1<<len(ids))
 for mask in range(1,len(size)):
  low=mask&-mask
  size[mask]=size[mask-low]+sizes[ids[low.bit_length()-1]]
 futures=[bit(set(g)) for g in x['future']]
 count=[sum(z&m==z for z in futures) for m in range(len(size))]
 overhead=sum(map(len,{encoded(h) for h in hints if h['at']<x['cutoff']}))
 out={k:x[k] for k in ('group','seed')}
 for cap in ('60','80'):
  v=r[cap];budget=v['budget'];b0=v['results']['recent'];b1=v['results']['lookups']
  assert budget==sum(sizes.values())*int(cap)//100
  recent=bit(b0['ids']);lookups=bit(b1['ids'])
  assert size[recent]==b0['total'] and size[lookups]==b1['total']
  assert count[recent]==len(b0['complete']) and count[lookups]==len(b1['complete'])
  need=0
  for i in set(b0['complete']+b1['complete']):need|=futures[i]
  all_gold=0
  for m in futures:all_gold|=m
  modes={}
  for n,m in (('recent_rows',recent),('raw_union',recent|lookups),('task_union',need),('all_gold',all_gold)):
   def bound(b):
    best=max((count[z] for z in range(len(size)) if z&m==m and size[z]<=b),default=None)
    return dict(feasible=best is not None,complete=best,headroom=b-size[m])
   modes[n]=dict(no_hints=bound(budget),charged=bound(budget-overhead))
  selected=set(b0['ids']);remaining=budget-size[recent]
  charged=False
  if overhead<=remaining:
   remaining-=overhead; charged=True
   for i in by_scope(rows,hints,x['cutoff']):
    if i not in selected and sizes[i]<=remaining:remaining-=sizes[i];selected.add(i)
  chosen=bit(selected)
  assert chosen&recent==recent and size[chosen]+int(charged)*overhead<=budget
  out[cap]=dict(modes=modes,greedy=dict(charged=charged,complete=count[chosen],
         gain=count[chosen]-count[recent],rows_added=len(selected)-len(b0['ids']),
         hint_cost=overhead,slack=budget-size[recent]))
 return out

traces=[]
for x in bank():
 r=replay(x,False)
 assert r==replay(x,True)
 traces.append(r)
summary={}
for cap in ('60','80'):
 d={}
 for r in traces:
  z=r[cap]
  for mode,vs in z['modes'].items():
   for charge,v in vs.items():
    c=d.setdefault(mode,{}).setdefault(charge,Counter())
    c.update(total=1,feasible=int(v['feasible']),complete_among_feasible=v['complete'] or 0)
  g=z['greedy']
  d.setdefault('greedy',Counter()).update(banks=1,charged=int(g['charged']),complete=g['complete'],gain=g['gain'],rows_added=g['rows_added'])
 summary[cap]=d
print(json.dumps(dict(summary=summary,trace=traces),separators=(',',':'),ensure_ascii=False))
