import json,tempfile
from collections import Counter
from pathlib import Path
from src.infinito3.memory import RuleBasedMemoryGate
from src.infinito3.mcp_server import AgentMemory
from fixture import cases
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def replay(reverse=False):
 pools={};learn=Counter();seen=Counter();allcases=list(cases())
 with tempfile.TemporaryDirectory() as td:
  for group,family,v,rows,gold in reversed(allcases) if reverse else allcases:
   mm=AgentMemory(str(Path(td)/(f'{group}-{family}-{v}.db')))
   result={}; useful=set().union(*map(set,gold))
   try:
    for i,code,source,s,r in reversed(rows) if reverse else rows:
     mark=mm.remember(s,project=group,source=source,kind='fact',date='2026-03-10')
     assert mark.startswith('Remembered as ')
     rid=mark.split()[2].rstrip('.')
     got=json.loads(mm.get_memory(rid))['memory']; got['id']=code;got['at']=r
     result[i]=got
     if group=='training':
      seen[source]+=1;learn[source]+=i in useful
   finally:mm.close()
   pools[(group,family,v)]=(result,gold,useful)
 trace=[]
 for key,(rows,gold,useful) in sorted(pools.items()):
  if key[0]=='training':continue
  cost={i:len(enc(r)) for i,r in rows.items()}
  g=RuleBasedMemoryGate()
  ranks={i:g.evaluate(r['content']).importance for i,r in rows.items()}
  rate={i:learn[r['source']]/seen[r['source']] for i,r in rows.items()}
  recent=sorted(rows,key=lambda i:-rows[i]['at'])
  sorts={'all':recent,'recent':recent,'gate':sorted(recent,key=lambda i:-ranks[i]),'learned':sorted(recent,key=lambda i:-rate[i]),'bounded':sorted(recent,key=lambda i:(-(rows[i]['at']//3),-rate[i]))}
  for pct in (60,80):
   cap=pct*sum(cost.values())//100
   arms={}
   for arm,order in sorts.items():
    picked=set(); used=0
    for i in order:
     if arm=='all' or used+cost[i]<=cap:picked.add(i);used+=cost[i]
    arms[arm]=dict(used=used,ids=sorted(rows[i]['id'] for i in picked),useful=len(picked&useful),missed=len(useful-picked),noise=len(picked-useful),done=[j for j,t in enumerate(gold) if set(t)<=picked])
   for arm,x in arms.items():
    x['lost_recent']=len(set(arms['recent']['done'])-set(x['done']))
    x['lost_gate']=len(set(arms['gate']['done'])-set(x['done']))
   trace.append(dict(group=key[0],family=key[1],variant=key[2],cap=cap,pct=pct,arms=arms))
 return dict(training={k:[learn[k],seen[k]] for k in sorted(seen)},trace=trace)
def main():
 r=replay();assert r==replay(True)
 counts={}
 for case in r['trace']:
  for arm,x in case['arms'].items():
   acc=counts.setdefault(case['group'],{}).setdefault(case['pct'],{}).setdefault(arm,Counter())
   acc.update(cases=1,done=len(x['done']),useful=x['useful'],missed=x['missed'],noise=x['noise'],bytes=x['used'],lost_recent=x['lost_recent'],lost_gate=x['lost_gate'])
 r['metrics']=counts
 print(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False))
if __name__=='__main__':main()
