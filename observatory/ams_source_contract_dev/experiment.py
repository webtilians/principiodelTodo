from collections import Counter,defaultdict
import json
from fixture import bank
arms=('all','recent','lookups','scope','revision','contract')
signals=arms[3:]
def enc(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def select(b,k,arm):
 cutoff=b['cutoff'];rows={r['id']:r for r in b['rows'] if r['at']<cutoff}
 costs={i:len(enc(r)) for i,r in rows.items()}; cap=sum(costs.values())*k//100
 events={enc(e):e for e in b['events'] if e['at']<cutoff}
 fee=sum(map(len,events)) if arm in signals else 0
 counts=Counter(i for i,t in b['reads'] if t<cutoff)
 recent=sorted(rows,key=lambda i:(-rows[i]['at'],i))
 matching=set()
 if arm in signals:
  latest=defaultdict(list)
  for e in events.values():
   if not e['signed']:continue
   g=latest[e['task']]
   if g and g[0]['at']>e['at']:continue
   if not g or g[0]['at']<e['at']:g.clear()
   g.append(e)
  for task,evs in sorted(latest.items()):
   if arm=='contract' and len(evs)!=1:continue
   for e in evs:
    if e['state']!='open' or (arm=='contract' and not all(e[f] for f in ('p','f','v','s'))):continue
    cols=('p','f') if arm=='scope' else ('p','f','v') if arm=='revision' else ('p','f','v','s')
    hits=[i for i in recent if all(rows[i][f]==e[f] for f in cols)]
    if hits and (arm!='contract' or len(hits)==1):matching.add(hits[0])
 picked=set(); promoted=[]; spent=0
 def add(i,lim):
  nonlocal spent
  if i not in picked and spent+costs[i]<=lim:
   spent+=costs[i];picked.add(i)
   return True
 if arm in signals:
  for i in recent:
   if i in matching and add(i,min(cap-fee,cap*22//100)):promoted.append(i)
 for i in sorted(recent,key=lambda i:-counts[i]) if arm=='lookups' else recent:
  add(i,sum(costs.values()) if arm=='all' else cap-fee)
 assert arm=='all' or spent+fee<=cap
 return dict(ids=sorted(picked),bytes=spent+fee,overhead=fee,promoted=promoted)
trace=[]
for x in bank():
 g=[set(a) for a in x['expected']];all_use=set.union(*g)
 r={z:x[z] for z in ('group','seed','expected')}
 reverse=x|{k:x[k][::-1] for k in ('rows','events','reads')}
 filtered=x|{'events':[e for e in x['events'] if e['at']<x['cutoff']]}
 for cap in (60,80):
  scores={}
  for a in arms:
   y=select(x,cap,a)
   assert y==select(reverse,cap,a)==select(filtered,cap,a)
   chosen=set(y['ids'])
   y.update(complete=[i for i,needed in enumerate(g) if needed<=chosen],useful=len(chosen&all_use))
   scores[a]=y
  if x['group'] in ('closed','conflict','missing','unseen'):
   assert not scores['contract']['promoted']
  r[cap]=scores
 trace.append(r)
metrics={}
for cap in (60,80):
 t={}
 for r in trace:
  o=r[cap]
  for a,s in o.items():
   for grp in ('all',r['group']):
    c=t.setdefault(grp,{k:Counter() for k in arms})[a]
    c.update(total_tasks=len(r['expected']),complete=len(s['complete']),useful=s['useful'],
             bytes=s['bytes'],overhead=s['overhead'],promoted=len(s['promoted']),
             **{'loss_'+k:len(set(o[k]['complete'])-set(s['complete'])) for k in ('recent','lookups','scope')})
 metrics[cap]=t
a='contract'
gate=metrics[80]['all'][a]['complete']>max(metrics[80]['all'][k]['complete'] for k in ('recent','lookups','scope')) and all(
 t['all'][a]['loss_'+k]==0 and all(g[a]['complete']>=g[k]['complete'] for n,g in t.items() if n!='all')
 for t in metrics.values() for k in ('recent','lookups','scope'))
print(json.dumps(dict(metrics=metrics,passes=gate,trace=trace),separators=(',',':'),ensure_ascii=False))
