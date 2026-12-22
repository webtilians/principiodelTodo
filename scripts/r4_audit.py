"""Descriptive audit only. Print DEV text locally with --inspect."""
from b100_r4 import *
from r4_score import dev as recorded

def audit(arm,i):
    data = json.loads(Path('dev.json').read_bytes())
    name,requests,_,stream,_ = data[i]
    facts = {f['fact_id']:f['surface_form'] for p in json.loads(Path('profiles.json').read_bytes())
             if p['profile_id']==name.split(':')[0] for f in p['facts']}
    expected = recorded(arm,1)[i]['removed']
    if not expected:
        return
    with tempfile.TemporaryDirectory() as tmp:
        s = Session(Path(tmp)/'db',arm)
        sources,events = {},[]
        for j,(t,stamp,ids) in enumerate(stream):
            n = len(s.removed)
            d,_ = s.send(t,stamp)
            if d.forget_request:
                for k in s.removed[n:]:
                    events.append((sources[k],j))
            for k in d.stored_memory_ids:
                sources.setdefault(k,j)
        assert sorted(k for k,_ in events)==expected
        rows = [norm(x.content) for x in s.db.all(include_inactive=True)]
        s.db.close()
        for k,j in sorted(events):
            t,_,ids = stream[k]
            if arm=='D' or not ids or '--all' in sys.argv:
                print(arm,i,k,[(key,facts.get(key)) for key in ids])
                print(' '.join(('+' if norm(t[c.start:c.end]) and any(norm(t[c.start:c.end]) in r for r in rows) else '-')+t[c.start:c.end].strip()
                            for c in Indexed().add(type('Row',(),dict(content=t,id='x'))())))

if __name__=='__main__':
    for a in 'BCD':
        p=json.loads(Path(f'runs/0{a}-panel.json').read_text())
        for para,known in itertools.product(range(2),repeat=2):
            c=Counter()
            for item in p:
                if item['case'][2:]!=[para,known]:
                    continue
                pre,*post=item['snapshots']
                c.update(dict(initial_store=pre[:2]==['111101']*2,
                              initial_packet=pre[2]=='111101',
                              storage_sequence=pre[:2]==['111101']*2 and all(x[:2]==['000101']*2 for x in post[:2]) and post[2][:2]==['000111']*2,
                              independent_storage=all(x[3]==x[5]=='1' for stage in post for x in stage[:2]),
                              independent_packet=all(stage[2][3]==stage[2][5]=='1' for stage in post)))
            print(a,para,known,dict(c))
    if '--inspect' in sys.argv:
        for a,i in itertools.product('CD',range(1,4)):
            audit(a,i)
