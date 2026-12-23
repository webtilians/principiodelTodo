from collections import Counter
import json
from fixture import bank

arms=('all','recent','lookups','accepted')
def encoded(r):
 return (json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def select(recs,events,cutoff,cap,arm):
 live={r['id']:r for r in recs if r['at']<cutoff}
 seen={}
 for e in events:
  if e['at']>=cutoff:continue
  assert e['record'] in live and live[e['record']]['at']<=e['at']
  if e['id'] in seen:
   assert seen[e['id']]==e
  seen[e['id']]=e
 counts=Counter(e['record'] for e in seen.values() if arm=='lookups' or (arm=='accepted' and e['accepted']))
 order=sorted(live.values(),key=lambda r:(-counts[r['id']],-r['at'],r['id']))
 out=[]; used=0
 for r in order:
  size=len(encoded(r))
  if arm=='all' or used+size<=cap:
   out.append(r['id']);used+=size
 return sorted(out),used

traces=[]
for b in bank():
 recs,events,cutoff=(b[k] for k in ('records','events','cutoff'))
 old=[e for e in events if e['at']<cutoff]
 uniq={e['id']:e for e in old}
 assert len(uniq)<len(old)
 unique_events=list(uniq.values())
 sizes={r['id']:len(encoded(r)) for r in recs if r['at']<cutoff}
 golds=[set(p) for p in b['future']]
 useful=set().union(*golds)
 assert useful<=sizes.keys() and len(golds)==len({tuple(sorted(x)) for x in golds})
 trace={k:b[k] for k in ('group','seed')}
 trace['future']=b['future']
 trace['full_bytes']=sum(sizes.values())
 for ratio in (60,80):
  cap=sum(sizes.values())*ratio//100
  outs={}
  for a in arms:
   ids,used=select(recs,events,cutoff,cap,a)
   assert (ids,used)==select(recs[::-1],events[::-1],cutoff,cap,a)==select(recs,unique_events,cutoff,cap,a)
   assert a=='all' or used<=cap
   selected=set(ids)
   outs[a]=dict(ids=ids,bytes=used,irrelevant_bytes=sum(sizes[i] for i in selected-useful),
                 present=len(selected&useful),complete=[i for i,g in enumerate(golds) if g<=selected])
  trace[ratio]=dict(cap=cap,useful=len(useful),outcomes=outs)
 traces.append(trace)
metrics={}
for p in (60,80):
 table={}
 for r in traces:
  v=r[p];o=v['outcomes']
  for a,s in o.items():
   for group in ('all',r['group']):
    c=table.setdefault(group,{x:Counter() for x in arms})[a]
    c.update(banks=1,tasks=len(r['future']),complete=len(s['complete']),useful=v['useful'],
             present=s['present'],bytes=s['bytes'],unused_bytes=0 if a=='all' else v['cap']-s['bytes'],
             irrelevant_bytes=s['irrelevant_bytes'],
             loss_recent=len(set(o['recent']['complete'])-set(s['complete'])),
             loss_lookups=len(set(o['lookups']['complete'])-set(s['complete'])))
 metrics[p]=table
candidate=lambda p,g:metrics[p][g]['accepted']
gate=candidate(80,'all')['complete']>max(metrics[80]['all'][x]['complete'] for x in ('recent','lookups')) and all(
 candidate(p,'all')['loss_'+x]==0 and all(candidate(p,g)['present']>=metrics[p][g][x]['present'] for g in metrics[p] if g!='all')
 for p in metrics for x in ('recent','lookups'))
print(json.dumps(dict(metrics=metrics,passes=gate,trace=traces),separators=(',',':'),ensure_ascii=False))
