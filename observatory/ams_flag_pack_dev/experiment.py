from collections import Counter
import json,re,sqlite3,sys
from pathlib import Path
root=Path(__file__).parent
make=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ams_qualified_pack_dev'
git=Path(sys.argv[2]) if len(sys.argv)>2 else root.parent/'ams_git_claim_pack_dev'/'experiment.py'
env={}
sys.argv=[sys.argv[0],str(git)]
exec((make/'experiment.py').read_text().split('\ntrace=replay(False)',1)[0].replace('root=Path(__file__).parent',f'root=Path({str(make)!r})'),env)
modes=('lexical','all_flags','scoped_flags')
flag_map={'--dry-run':'-n','--question':'-q','--touch':'-t'}
pattern=re.compile(r'(?<![\w-])(?:--dry-run|--question|--touch|-[nqt])(?![\w-])')
ignored=re.compile(r'(?i)\b(?:no|excepto|sin|en lugar de)\s+[`"«\']?\s*$')
def flags(s,scoped=False):
 return {flag_map.get(m[0],m[0]) for m in pattern.finditer(s)
         if not (scoped and ignored.search(s[:m.start()]))}
src=(make/'experiment.py').read_text()
portion=src.split('def optimize',1)[1].split('\ndef replay',1)[0]
old='score=(len(found&wanted),'
assert portion.count(old)==1
decl='def optimize'+portion.replace('budget,close):','budget,close,mode):',1).replace(
 old,'score=(len((set().union(*(flagset(a[2]) for a in group))) & flagset(q,mode=="scoped_flags")) if mode!="lexical" else 0,len(found&wanted),')
env['flagset']=flags
exec(decl,env)
bank=json.loads((make/'bank.json').read_text())
new=json.loads((root/'bank.json').read_text())
questions=[[q,'regression',g] for q,g in bank['questions']]+[[q,typ,g] for typ,q,g in new]
assert {g for _,g,_ in questions}=={'regression','short','long','two','negative','no_flag'}
totals={}
def run(reverse):
 docks=bank['docs'][::-1] if reverse else bank['docs']
 db=sqlite3.connect(':memory:')
 db.execute('CREATE VIRTUAL TABLE lex USING fts5(id UNINDEXED, body)')
 db.executemany('INSERT INTO lex VALUES(?,?)',[(d[0],' '.join(d[2])) for d in docks])
 emb=env['env']['HashEmbeddingProvider'](128)
 a=[]
 for q,typ,g in questions:
  c=env['env']['ranking'](docks,q,db,emb)
  avail={f'{r[0]}.{i}' for r in c for i in range(len(r[2]))}
  by_budget={}
  for k in (220,360):
   by_budget[k]={m:env['optimize'](c,q,k,True,m) for m in modes}
  a.append(dict(q=q,group=typ,gold=g,absent=sorted(set(g)-avail),asked=sorted(flags(q)),scoped=sorted(flags(q,True)),results=by_budget))
 return a
trace=run(False)
assert trace==run(True)
for budget in (220,360):
 t={}
 for r in trace:
  typ=r['group']
  groups=[typ]+([] if typ=='regression' else ['new_total'])
  gold=set(r['gold'])
  outcomes=r['results'][budget]
  for grp in groups:
   cells=t.setdefault(grp,{m:Counter() for m in modes})
   for m,out in outcomes.items():
    picked=set(out['ids'])
    usable={i for i in picked if env['valid'](i,picked)}
    cells[m].update(dict(n=1,total_gold=len(gold),usable=len(gold&usable),complete=gold<=usable,
      absent=len(r['absent']),lost_baseline=gold<=set(outcomes['lexical']['ids']) and not gold<=usable))
 totals[budget]=t
g=totals[360]
passed=(not any(g[k]['scoped_flags']['lost_baseline'] for k in ('new_total','regression'))
        and g['new_total']['scoped_flags']['complete']>g['new_total']['lexical']['complete']
        and all(totals[220][k]['scoped_flags']['usable']>=totals[220][k]['lexical']['usable'] for k in ('new_total','regression')))
print(json.dumps(dict(totals=totals,passed_dev_gate=passed,trace=trace),indent=2,ensure_ascii=False))
