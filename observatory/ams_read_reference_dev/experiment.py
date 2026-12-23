from collections import Counter
import json,sqlite3,sys
from pathlib import Path
from infinito3.persistent_memory import HashEmbeddingProvider
root=Path(__file__).parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ams_git_claim_pack_dev'/'experiment.py'
env={}
exec(base.read_text().split('\nb=json.loads',1)[0].replace('r[0]))[:4]','r[0]))'),env)
b=json.loads((root/'bank.json').read_text())
arms=('hybrid','forecast','guard4','guard5','indexed')
def replay(reverse):
 rows=b['docs'][::-1] if reverse else b['docs']
 out=[]
 with sqlite3.connect(':memory:') as db:
  db.execute('CREATE TABLE docs(id TEXT,p TEXT,f TEXT,v TEXT,s TEXT,t0 INT,t1 INT,ttl INT,body TEXT)')
  db.execute('CREATE INDEX contract ON docs(p,f,v,s,t0,ttl)')
  db.executemany('INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)',rows)
  e=HashEmbeddingProvider(128)
  for kind,p,at,mode,q,ref,forecast,gold in b['cases']:
   explicit=mode in ('current','historical')
   eligible=[r for r in rows if r[1]==p and r[5]<=at<r[7] and (mode!='current' or at<r[6])]
   tmp=[(r[0],r[4],[r[8]]) for r in eligible]
   db.execute('DROP TABLE IF EXISTS lex')
   db.execute('CREATE VIRTUAL TABLE lex USING fts5(id UNINDEXED,body)')
   db.executemany('INSERT INTO lex VALUES(?,?)',[(r[0],r[8]) for r in eligible])
   rank=env['ranking'](tmp,q,db,e)
   ids=[r[0] for r in rank]
   table={r[0]:r for r in eligible}
   strategies={}
   for a in arms:
    status='search'; extra=0
    candidate=ids[:4]
    if a=='forecast' and forecast:
     hit=next((i for i in ids if table[i][1:5]==forecast),None)
     if hit:candidate=[hit]+[i for i in candidate if i!=hit][:3]
    if explicit and a in ('guard4','guard5','indexed'):
     got=[]
     # One logical scoped index read, also needed by guarded comparators to reject ambiguous refs
     # even when one matching document is absent from the shortlist.
     if ref and ref[0]==p:
      got=db.execute('SELECT id FROM docs WHERE p=? AND f=? AND v=? AND s=? AND t0<=? AND ttl>? AND (?=0 OR t1>?) ORDER BY id LIMIT 2',(*ref,at,at,int(mode=='current'),at)).fetchall()
      extra=1
     winner=got[0][0] if len(got)==1 else None
     status='ambiguous' if len(got)>1 else 'unresolved'
     if winner and (a=='indexed' or winner in ids[:(5 if a=='guard5' else 4)]):
      candidate=[winner];status='resolved'
     else:candidate=[]
    assert len(candidate)<=4
    budgets={}
    for k in (220,360):
     picked=[];used=0
     for i in candidate:
      r=table[i]
      data=(' '.join(r[:5])+' '+r[8]+'\n').encode()
      if used+len(data)<=k:
       picked.append(i);used+=len(data)
     if explicit:complete=(set(picked)==set(gold) and
             (status=='resolved' if gold else status in ('ambiguous','unresolved')))
     else:complete=set(gold)<=set(picked)
     budgets[k]=dict(picked=picked,bytes=used,complete=complete)
    strategies[a]=dict(status=status,extra=extra,candidate=candidate,budgets=budgets)
   out.append(dict(kind=kind,mode=mode,q=q,gold=gold,strategies=strategies))
 return out

tr=replay(False)
assert tr==replay(True)
metrics={}
for cap in (220,360):
 stats={}
 for r in tr:
  for a,s in r['strategies'].items():
   cur=s['budgets'][cap]
   for grp in ('all',r['kind']):
    c=stats.setdefault(grp,{x:Counter() for x in arms})[a]
    c.update(n=1,complete=int(cur['complete']),wrong_explicit=int(r['mode'] in ('current','historical') and bool(set(cur['picked'])-set(r['gold']))),
      extra_reads=s['extra'],usable=len(set(cur['picked'])&set(r['gold'])))
 metrics[cap]=stats
passed=all(t['all']['indexed']['wrong_explicit']==0 and all(
 r['strategies']['indexed']['budgets'][k]==r['strategies']['hybrid']['budgets'][k]
 for r in tr if r['kind']=='regular') for k,t in metrics.items()
 ) and sum(metrics[360][g]['indexed']['complete'] for g in ('old_exact','current_exact')) > sum(
 metrics[360][g]['guard4']['complete'] for g in ('old_exact','current_exact'))
print(json.dumps(dict(metrics=metrics,passes=passed,trace=tr),ensure_ascii=False,separators=(',',':')))
