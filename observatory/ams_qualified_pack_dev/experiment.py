from collections import Counter
import itertools,json,sqlite3,sys
from pathlib import Path
root=Path(__file__).parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'ams_git_claim_pack_dev'/'experiment.py'
env={}
exec(base.read_text().split('\nb=json.loads',1)[0],env)
bank=json.loads((root/'bank.json').read_text())
edges={k:set(v) for k,v in bank['edges'].items()}
def prerequisites(id):
    found=set()
    todo=list(edges.get(id,()))
    while todo:
        n=todo.pop()
        assert n!=id
        if n not in found:
            found.add(n)
            todo.extend(edges.get(n,()))
    return found
dep={k:prerequisites(k) for k in edges}
def valid(id,ids):
    return dep.get(id,set())<=ids
def optimize(c,q,budget,close):
    atoms=[(f'{id}.{i}',src,s,rank) for rank,(id,src,rows) in enumerate(c) for i,s in enumerate(rows)]
    wanted=env['terms'](q)
    best=None
    for flags in itertools.product((0,1),repeat=len(atoms)):
        group=[a for f,a in zip(flags,atoms,strict=True) if f]
        ids={a[0] for a in group}
        if close and any(not valid(i,ids) for i in ids):
            continue
        data='\n'.join(f'{i} [{src}] {s}' for i,src,s,_ in group).encode()
        if len(data)>budget:
            continue
        found=set().union(*(env['terms'](a[2]) for a in group))
        score=(len(found&wanted),sum((60,30,20,15)[a[3]] for a in group),-len(data))
        if best is None or score>best[0]:
            best=(score,{'ids':[a[0] for a in group],'bytes':len(data)})
    return best[1]
def replay(reverse):
    docs=bank['docs'][::-1] if reverse else bank['docs']
    db=sqlite3.connect(':memory:')
    db.execute('CREATE VIRTUAL TABLE lex USING fts5(id UNINDEXED, body)')
    db.executemany('INSERT INTO lex VALUES(?,?)',[(d[0],' '.join(d[2])) for d in docs])
    emb=env['HashEmbeddingProvider'](128)
    all_rows=[]
    for q,g in bank['questions']:
        c=env['ranking'](docs,q,db,emb)
        ids={f'{r[0]}.{i}' for r in c for i in range(len(r[2]))}
        budgets={}
        for k in (220,360):
            budgets[k]={'whole':env['pack'](c,q,k,'whole'),
                        'greedy':env['pack'](c,q,k,'query_coverage'),
                        'optimal':optimize(c,q,k,False),
                        'closed':optimize(c,q,k,True)}
        all_rows.append(dict(question=q,gold=g,absent=sorted(set(g)-ids),
                             candidates=[r[0] for r in c],budgets=budgets))
    db.close()
    return all_rows
trace=replay(False)
assert trace==replay(True)
totals={b:{a:Counter() for a in ('whole','greedy','optimal','closed')} for b in (220,360)}
for row in trace:
    g=set(row['gold'])
    for b,outcomes in row['budgets'].items():
        metrics={}
        for a,out in outcomes.items():
            present=set(out['ids'])
            usable={i for i in present if valid(i,present)}
            metrics[a]=(g<=usable,usable,present)
        for a,(complete,usable,present) in metrics.items():
            totals[b][a].update(dict(n=1,total_gold=len(g),raw_exact=len(g&present),usable_exact=len(g&usable),complete=complete,
             omissions_candidate=len(row['absent']),missing_qualifiers=len(present-usable),bytes=outcomes[a]['bytes'],
             lost_whole=metrics['whole'][0] and not complete,lost_optimal=metrics['optimal'][0] and not complete,
             lost_greedy=metrics['greedy'][0] and not complete))
gate=totals[360]['closed']
passed=(gate['missing_qualifiers']==gate['lost_whole']==gate['lost_optimal']==gate['lost_greedy']==0 and
        gate['usable_exact']>=max(totals[360][a]['usable_exact'] for a in ('whole','optimal','greedy')))
print(json.dumps(dict(totals=totals,passed_dev_gate=passed,trace=trace),ensure_ascii=False,indent=2))
