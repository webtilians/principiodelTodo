from collections import Counter
import json,re,sqlite3,unicodedata
from pathlib import Path
from infinito3.persistent_memory import HashEmbeddingProvider

BUDGETS=(220,360)
ARMS=('whole','query_coverage','doc_first')
STOP=set('para porque cómo como qué que los las una con del por son sin está están quisiera hace han esto tipo'.split())
def terms(s):
 s=''.join(c for c in unicodedata.normalize('NFD',s.casefold()) if not unicodedata.combining(c))
 return {w for w in re.findall(r'\b[a-z0-9]{2,}\b',s) if w not in STOP}

def ranking(docs,q,db,emb):
 query=emb.embed(q)
 def cos(r):
  z=emb.embed(' '.join(r[2]))
  return sum(a*b for a,b in zip(z,query,strict=True))
 sem={r[0]:i for i,r in enumerate(sorted(docs,key=lambda d:(-cos(d),d[0])),1)}
 match=' OR '.join('"'+w+'"' for w in sorted(terms(q)))
 lex={i:j for j,(i,) in enumerate(db.execute('SELECT id FROM lex WHERE lex MATCH ? ORDER BY bm25(lex),id',(match,)),1)} if match else {}
 return sorted(docs,key=lambda r:(-(1/(60+sem[r[0]])+(1/(60+lex[r[0]]) if r[0] in lex else 0)),r[0]))[:4]

def pack(candidates,q,budget,arm):
 atoms=[(f'{id}.{i}',src,s,rank) for rank,(id,src,rows) in enumerate(candidates) for i,s in enumerate(rows)]
 picked=[]
 def raw(a):
  return '\n'.join(f'{i} [{src}] {s}' for i,src,s,_ in a).encode()
 def try_add(a):
  if len(raw(picked+a))<=budget:
   picked.extend(a)
   return True
  return False
 if arm=='whole':
  for j in range(len(candidates)):
   try_add([a for a in atoms if a[3]==j])
 else:
  wanted=terms(q)
  seen=set()
  def choose(a):
   return (-len(wanted & terms(a[2])-seen),a[3],a[0])
  if arm=='doc_first':
   for j in range(len(candidates)):
    best=min((a for a in atoms if a[3]==j),key=choose)
    if try_add([best]): seen |= terms(best[2])
  remaining=[a for a in atoms if a not in picked]
  while remaining:
   a=min(remaining,key=choose)
   remaining.remove(a)
   if try_add([a]): seen |= terms(a[2])
 assert len(raw(picked))<=budget
 return {'ids':[a[0] for a in picked],'bytes':len(raw(picked))}

b=json.loads(Path(__file__).with_name('bank.json').read_text())
ref={}
for order in ('normal','reverse'):
 docs=b['docs'] if order=='normal' else b['docs'][::-1]
 db=sqlite3.connect(':memory:')
 db.execute('CREATE VIRTUAL TABLE lex USING fts5(id UNINDEXED, body)')
 db.executemany('INSERT INTO lex VALUES(?,?)',[(d[0],' '.join(d[2])) for d in docs])
 emb=HashEmbeddingProvider(128)
 traces=[]
 for q,gold,group in b['questions']:
  c=ranking(docs,q,db,emb)
  available={f'{r[0]}.{i}' for r in c for i in range(len(r[2]))}
  traces.append(dict(question=q,group=group,gold=gold,candidates=[r[0] for r in c],
       absent_candidate=sorted(set(gold)-available),
       outputs=[{a:pack(c,q,k,a) for a in ARMS} for k in BUDGETS]))
 db.close()
 if order=='normal': ref=traces
 else: assert traces==ref
totals={}
for j,k in enumerate(BUDGETS):
 t={a:Counter() for a in ARMS}
 for case in ref:
  gold=set(case['gold'])
  outcomes=case['outputs'][j]
  good={a:gold<=set(p['ids']) for a,p in outcomes.items()}
  for a,p in outcomes.items():
   t[a].update(dict(n=1,exact_atoms=len(gold&set(p['ids'])),atoms=len(gold),complete=good[a],
     retrieval_missing=len(case['absent_candidate']),packing_missing=len(gold-set(p['ids']))-len(case['absent_candidate']),
     bytes=p['bytes'],losses_whole=good['whole'] and not good[a],
     losses_coverage=good['query_coverage'] and not good[a]))
 totals[k]=t
d=totals[360]['doc_first']
passes=(d['complete']>max(totals[360][a]['complete'] for a in ARMS[:-1]) and not d['losses_whole'] and not d['losses_coverage']
 and all(totals[k]['doc_first']['exact_atoms']>=max(totals[k][a]['exact_atoms'] for a in ARMS[:-1]) for k in BUDGETS))
print(json.dumps(dict(totals=totals,passed_dev_gate=passes,trace=ref),indent=2,ensure_ascii=False))
