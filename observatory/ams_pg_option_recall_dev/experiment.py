from collections import Counter
import itertools,json,re,sqlite3,sys
from pathlib import Path
from infinito3.persistent_memory import HashEmbeddingProvider

root=Path(__file__).parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ams_git_claim_pack_dev'/'experiment.py'
env={}
exec(base.read_text().split('\nb=json.loads',1)[0].replace('r[0]))[:4]','r[0]))'),env)
b=json.loads((root/'bank.json').read_text())
alias={'--schema':'-n','--exclude-schema':'-N','--table':'-t','--exclude-table':'-T',
 '--schema-only':'-s','--superuser':'-S','--trigger':'-T','--function':'-P','--dbname':'-d',
 '--data-only':'-a','--statistics-only':'--statistics-only','--disable-triggers':'--disable-triggers'}
pattern=re.compile(r'(?<![\w-])(?:'+ '|'.join(map(re.escape,sorted(alias,key=len,reverse=True)))+r'|-[nNtTsSPda])(?![\w-])')
ignored=re.compile(r"""(?i)\b(?:no|excepto|sin|en lugar de)\s*[`"«']?\s*$""")
def flags(s,scoped=False):
 return {alias.get(m[0],m[0]) for m in pattern.finditer(s)
         if not (scoped and ignored.search(s[:m.start()]))}
cmd=re.compile(r'\bpg_(dump|restore)\b')
arms=('hybrid','literal','scoped')
def rank(q,docks,db,emb):
 hybrid=env['ranking'](docks,q,db,emb)
 assert len(hybrid)==len(docks)
 names=set(cmd.findall(q))
 def rerank(mode):
  if mode=='hybrid' or (mode=='scoped' and len(names)!=1):return hybrid[:4]
  target=flags(q,mode=='scoped')
  def score(d):
   name=d[1].removesuffix('18')
   return len(target & flags(' '.join(d[2]))) if mode!='scoped' or name in names else 0
  return sorted(hybrid,key=lambda d:-score(d))[:4]
 return {a:rerank(a) for a in arms}

def pack(c,q,budget):
 atoms=[(f'{id}.{i}',src,s,rank) for rank,(id,src,rows) in enumerate(c) for i,s in enumerate(rows)]
 names=set(cmd.findall(q))
 wanted=env['terms'](q)
 target=flags(q,True)
 options={i:(flags(s) if len(names)!=1 or src.removesuffix('18') in names else set()) for i,src,s,_ in atoms}
 best=None
 for mask in itertools.product((0,1),repeat=len(atoms)):
  group=[a for f,a in zip(mask,atoms,strict=True) if f]
  ids={a[0] for a in group}
  if any(not set(b['edges'].get(i,()))<=ids for i in ids):continue
  data='\n'.join(f'{i} [{src}] {s}' for i,src,s,_ in group).encode()
  if len(data)>budget:continue
  lex=set().union(*(env['terms'](a[2]) for a in group))
  matches=set().union(*(options[i] for i in ids))
  score=(len(matches&target),len(lex&wanted),sum((60,30,20,15)[a[3]] for a in group),-len(data))
  if best is None or score>best[0]:best=(score,{'ids':sorted(ids),'bytes':len(data)})
 return best[1]

def replay(reverse):
 docks=b['docs'][::-1] if reverse else b['docs']
 with sqlite3.connect(':memory:') as db:
  db.execute('CREATE VIRTUAL TABLE lex USING fts5(id UNINDEXED, body)')
  db.executemany('INSERT INTO lex VALUES(?,?)',[(d[0],' '.join(d[2])) for d in docks])
  emb=HashEmbeddingProvider(128)
  all_atoms={f'{d[0]}.{i}' for d in docks for i in range(len(d[2]))}
  trace=[]
  for group,q,*g in b['questions']:
   gold=set(g)
   assert gold and gold<=all_atoms and all(set(b['edges'].get(i,()))<=gold for i in gold)
   candidate=rank(q,docks,db,emb)
   row=dict(kind=group,query=q,gold=g,arms={})
   for a,c in candidate.items():
    avail={f'{d[0]}.{i}' for d in c for i in range(len(d[2]))}
    outputs={k:pack(c,q,k) for k in (220,360)}
    row['arms'][a]=dict(candidates=[d[0] for d in c],missing=sorted(gold-avail),outputs=outputs)
   trace.append(row)
 return trace

trace=replay(False)
assert trace==replay(True)
metrics={}
for size in (220,360):
 groups={}
 for row in trace:
  gold=set(row['gold'])
  baseline=gold<=set(row['arms']['hybrid']['outputs'][size]['ids'])
  for a,r in row['arms'].items():
   got=set(r['outputs'][size]['ids']); candidate_loss=len(r['missing'])
   for grp in ('all',row['kind']):
    m=groups.setdefault(grp,{x:Counter() for x in arms})[a]
    m.update(n=1,gold=len(gold),usable=len(gold&got),complete=int(gold<=got),
             candidate_loss=candidate_loss,packing_loss=len(gold-got)-candidate_loss,
             regression=int(baseline and not gold<=got))
 metrics[size]=groups
gate={}
for a in arms[1:]:
 gate[a]=all(metrics[k]['all'][a]['regression']==0 and
             metrics[k]['all'][a]['usable']>=metrics[k]['all']['hybrid']['usable'] for k in metrics
             ) and metrics[360]['all'][a]['complete']>metrics[360]['all']['hybrid']['complete']
print(json.dumps(dict(metrics=metrics,passes=gate,trace=trace),ensure_ascii=False,separators=(",",":")))
