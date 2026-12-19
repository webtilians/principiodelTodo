from collections import Counter
import json,re,sqlite3,sys
from pathlib import Path
root=Path(__file__).parent
borrow=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ams_pg_option_recall_dev'
git=Path(sys.argv[2]) if len(sys.argv)>2 else root.parent/'ams_git_claim_pack_dev'/'experiment.py'
env={}
sys.argv=[sys.argv[0],str(git)]
src=(borrow/'experiment.py').read_text()
exec(src.split('\ntrace=replay(False)',1)[0].replace('root=Path(__file__).parent',f'root=Path({str(borrow)!r})'),env)
original_pack=env['pack']
body=src.split('def pack',1)[1].split('\ndef replay',1)[0]
assert body.count('score=(len(matches&target),')==1
score="""pair_matches={(src.removesuffix('18'),opt) for i,src,_,_ in group
                    for opt in options[i]&target if src.removesuffix('18') in names}
  active=len(names)==2 and (mode=='both' or (mode=='guard' and cue.search(q)))
  score=(len(pair_matches) if active else len(matches&target),"""
env['cue']=re.compile(r'\b(?:en ambos|los dos|en cada|qué diferencia|igual en|frente a)\b',re.I)
exec('def pack'+body.replace('q,budget):','q,budget,mode):',1).replace('score=(len(matches&target),',score),env)
b=env['b']
old=[['regression',q,*g] for _,q,*g in b['questions']]
new=json.loads((root/'bank.json').read_text())
arms=('baseline','both','guard')
def replay(reverse):
 docs=b['docs'][::-1] if reverse else b['docs']
 with sqlite3.connect(':memory:') as db:
  db.execute('CREATE VIRTUAL TABLE lex USING fts5(id UNINDEXED,body)')
  db.executemany('INSERT INTO lex VALUES(?,?)',[(d[0],' '.join(d[2])) for d in docs])
  e=env['HashEmbeddingProvider'](128)
  all_atoms={f'{d[0]}.{i}' for d in docs for i in range(len(d[2]))}
  trace=[]
  for group,q,*g in old+new:
   assert set(g)<=all_atoms and all(set(b['edges'].get(i,()))<=set(g) for i in g)
   c=env['rank'](q,docs,db,e)['scoped']
   avail={f'{d[0]}.{i}' for d in c for i in range(len(d[2]))}
   trace.append(dict(group=group,q=q,gold=g,absent=sorted(set(g)-avail),
    trigger=bool(env['cue'].search(q)),candidates=[d[0] for d in c],
    scores={k:{a:env['pack'](c,q,k,a) for a in arms} for k in (220,360)}))
 return trace
trace=replay(False)
assert trace==replay(True)
metrics={}
for k in (220,360):
 t={}
 for r in trace:
  gold=set(r['gold'])
  assert r['scores'][k]['baseline']==original_pack([next(d for d in b['docs'] if d[0]==i) for i in r['candidates']],r['q'],k)
  base=gold<=set(r['scores'][k]['baseline']['ids'])
  for a,s in r['scores'][k].items():
   got=set(s['ids'])
   for grp in ('all',r['group']):
    c=t.setdefault(grp,{x:Counter() for x in arms})[a]
    miss=len(r['absent'])
    c.update(n=1,gold=len(gold),complete=int(gold<=got),usable=len(gold&got),
       regressed=int(base and not gold<=got),candidate_loss=miss,packing_loss=len(gold-got)-miss,
       outside_expected=len(got-gold))
 metrics[k]=t
gates={a:all(metrics[k]['all'][a]['regressed']==0 and
             metrics[k]['all'][a]['usable']>=metrics[k]['all']['baseline']['usable'] for k in metrics)
         and metrics[360]['comparison'][a]['complete']>metrics[360]['comparison']['baseline']['complete'] for a in arms[1:]}
print(json.dumps(dict(metrics=metrics,gates=gates,trace=trace),separators=(',',':'),ensure_ascii=False))
