from collections import Counter
import json
from pathlib import Path
import sqlite3

SCHEMA="""
CREATE TABLE state(generation INTEGER NOT NULL);
INSERT INTO state VALUES(1);
CREATE TABLE claims(id TEXT PRIMARY KEY, phase TEXT NOT NULL, published INT NOT NULL,
 effective INT NOT NULL, value TEXT NOT NULL, target TEXT, allowed INT NOT NULL);
CREATE INDEX scope_idx ON claims(phase,allowed,published,effective);
"""
ELIGIBLE="""
SELECT id,published,effective,value,target FROM claims
WHERE phase='S' AND allowed=1 AND published<=8 AND effective<=8
"""
ACTIVE="""
SELECT a.* FROM e a WHERE NOT EXISTS(
 SELECT 1 FROM e b WHERE b.target=a.id AND b.published>a.published AND b.effective>=a.effective
)
"""
SQL={
 "local": """WITH w AS (SELECT id,value FROM claims WHERE id IN (?,?) AND phase='S'
             AND allowed=1 AND published<=8 AND effective<=8)
             SELECT generation,(SELECT COUNT(DISTINCT value) FROM w),id,value
             FROM state LEFT JOIN w ON 1 ORDER BY id""",
 **{label:f"""WITH e AS ({ELIGIBLE}), a AS ({src}), w AS (SELECT id,value FROM a WHERE id IN (?,?))
 SELECT generation,(SELECT COUNT(DISTINCT value) FROM a),id,value
 FROM state LEFT JOIN w ON 1 ORDER BY id"""
    for label,src in (('raw','SELECT * FROM e'),('active',ACTIVE))}
}

def evaluate(case, decoys, reverse):
 db=sqlite3.connect(':memory:')
 db.executescript(SCHEMA)
 inv=case['rows']+[('other'+str(i),'T',4,4,'unrelated',None,1) for i in range(decoys)]
 db.executemany('INSERT INTO claims VALUES(?,?,?,?,?,?,?)',inv[::-1] if reverse else inv)
 ids=case['ids']+[None]*(2-len(case['ids']))
 results={}
 for k,s in SQL.items():
  operations=[0]
  def tick():
   operations[0]+=1
   return 0
  db.set_progress_handler(tick,1)
  data=db.execute(s,ids).fetchall()
  db.set_progress_handler(None,0)
  gen, count, *_=data[0]
  picked={}
  for _,_,i,v in data:
   if i is not None:
    picked.setdefault(v,i)
  cites=sorted(picked.values())
  size=len(json.dumps([[i,v] for v,i in picked.items()],ensure_ascii=False,separators=(',',':')).encode())
  if k!='local' and gen!=case.get('generation',1):
   decision=['unverified',[]]
  elif (k!='local' and (count!=len(picked) or count>2)) or size>320:
   decision=['partial',[]]
  else:
   decision=['missing' if not cites else 'answer' if len(cites)==1 else 'conflict',cites]
  results[k]=dict(decision=decision,vm_steps=operations[0],witnesses=len(decision[1]))
 db.close()
 return results

cases=json.loads(Path(__file__).with_name('bank.json').read_text())
suites={}
for decoy_count in (0,1000):
 counts={k:Counter() for k in SQL}
 traces=[]
 for c in cases:
  pair=[evaluate(c,decoy_count,rev) for rev in (False,True)]
  assert all(pair[0][arm]['decision']==pair[1][arm]['decision'] for arm in SQL)
  out=pair[0]
  for k,o in out.items():
   exact=o['decision']==c['gold']
   counts[k].update(dict(exact=exact,n=1,vm_steps=o['vm_steps'],witnesses=o['witnesses'],
       unsafe_complete=(not exact and o['decision'][0] in ('answer','conflict','missing')),
       losses_local=(not exact and out['local']['decision']==c['gold']),
       losses_raw=(not exact and out['raw']['decision']==c['gold'])))
  traces.append(dict(case=c['case'],gold=c['gold'],arms=out))
 a=counts['active']
 passed=not (a['unsafe_complete'] or a['losses_local'] or a['losses_raw']) and a['exact']>max(counts['raw']['exact'],counts['local']['exact'])
 suites[decoy_count]=dict(counts=counts,passed_dev_gate=passed,trace=traces)
print(json.dumps(suites,indent=2))
