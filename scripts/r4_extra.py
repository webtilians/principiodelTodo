"""Post hoc diagnostics. Do not replace frozen panel outcomes."""
from b100_r4 import *
from r4_score import dev as recorded

def surfaces(job):
    a,i,v = job
    name,requests,control,forget,_ = json.loads(Path('dev.json').read_bytes())[i]
    targets = {k for _,ids in requests for k in ids}
    facts = {f['fact_id']:norm(f['surface_form']).rstrip('.!?')
             for p in json.loads(Path('profiles.json').read_bytes()) if p['profile_id']==name.split(':')[0]
             for f in p['facts'] if f['fact_id'] in targets}
    with tempfile.TemporaryDirectory() as tmp:
        s = Session(Path(tmp)/'db',a)
        for t,stamp,_ in [control,forget][v]:
            s.send(t,stamp)
        rows = [norm(x.content) for x in s.db.all(include_inactive=True)]
        s.db.close()
        return [k for k,t in facts.items() if t and any(t in row for row in rows)]

def targeted(arm):
    # Positive retrieval controls deliberately include the answer. Only score
    # returned context, never the query. No generalization claim.
    original = Session.packet
    groups = Counter()
    try:
        queries = iter([x for target,_,alias,inference,neighbor,new,_ in CASES
                         for _ in range(8) for x in [[target,alias,inference,neighbor,new,'I collect rare orchids']]*4])
        def packet(session,q):
            return ' '.join(original(session,x) for x in next(queries))
        Session.packet = packet
        with tempfile.TemporaryDirectory() as tmp:
            import os
            cwd = Path.cwd()
            try:
                os.chdir(tmp)
                Path('runs').mkdir()
                panel((arm,0))
                cases = json.loads(Path(f'runs/0{arm}-panel.json').read_bytes())
            finally:
                os.chdir(cwd)
        for row in cases:
            groups.update(row['checks'])
        return dict(groups)
    finally:
        Session.packet = original

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for a,v in [('B',0),('B',1),('C',1),('D',1)]:
            keys = sorted(k for subset in pool.map(surfaces,[(a,i,v) for i in range(4)]) for k in subset)
            print(a,v,len(keys),keys,flush=True)
    for a in 'BCD':
        print(a,targeted(a))
