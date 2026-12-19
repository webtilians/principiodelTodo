from collections import Counter
import json,tempfile
from pathlib import Path
from src.infinito3.memory import RuleBasedMemoryGate
from src.infinito3.mcp_server import AgentMemory

root=Path(__file__).parent
bank=json.loads((root/'bank.json').read_text())
arms=('bare','source','project','annotated')
def replay(reverse):
 rt={}
 cases=list(enumerate(bank))
 with tempfile.TemporaryDirectory() as work:
  for i,(category,s,kind,target) in (reversed(cases) if reverse else cases):
   gate=RuleBasedMemoryGate().evaluate(s)
   obs={}
   for arm in arms:
    opts={'bare':{},'source':{'source':'DEV synthetic handover'},'project':{'project':'Marelia'},
        'annotated':{'project':'Marelia','source':'DEV synthetic handover','kind':kind,'date':'2026-03-10'}}[arm]
    mm=AgentMemory(str(Path(work)/f'{i}-{arm}.db'))
    try:
     state=mm.remember(s,**opts)
     scanned=json.loads(mm.list_memories_page())
     records=scanned['records']
     assert len(records)<=1 and bool(records)==state.startswith("Remembered as ")
     if arm=='annotated' and records:
      r=records[0]
      assert r['date']=='2026-03-10' and r['project']=='Marelia' and r['kind']==kind and r['source']=='DEV synthetic handover'
     obs[arm]=dict(stored=bool(records),record=records[0]['content'] if records else None)
    finally:mm.close()
   rt[i]=dict(category=category,text=s,future_use=target,kind=kind,gate=gate.should_store,reasons=gate.reasons, arms=obs)
 return rt
trace=replay(False)
assert trace==replay(True)
metrics={}
for r in trace.values():
 target=r['future_use']
 for a,v in list(r['arms'].items())+[('gate',dict(stored=r['gate']))]:
  for grp in ('all',r['category']):
   c=metrics.setdefault(grp,{x:Counter() for x in (*arms,'gate')})[a]
   c.update(n=1,future=int(target),admitted=int(v['stored']),useful=int(v['stored'] and target),noise=int(v['stored'] and not target),
      useful_lost_by_raw_gate=int(v['stored'] and target and not r['gate']))
print(json.dumps(dict(metrics=metrics,trace=trace),separators=(',',':'),ensure_ascii=False,sort_keys=True))
