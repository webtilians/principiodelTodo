"""Audit R4 replicas and display paired changes without raw passages."""
from pathlib import Path
from collections import Counter
import hashlib
import json

EXPECTED = ['13c396eec05bda60eac42b139ff59cfe0c8d1b9d7e3f1dc74059f7c860a75712',
            '35cc934c20a006007a9f6f317a54f4b73d53b5e53ec2927f2c50d3a18c160ab6',
            '8981fbca5b0631c5c9ecc4767bdffd23296f16c043421f2f42f2ecd8ed1b209d']

def verify():
    for a,h in zip('ABC',EXPECTED):
        for r in range(3):
            assert hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path('out').glob(f'{r}{a}*.json')))).hexdigest()==h
    paths = sorted(Path('runs').glob('0*.json'))
    assert len(paths)==19
    for p in paths:
        for r in '12':
            assert p.read_bytes()==p.with_name(r+p.name[1:]).read_bytes(),p
    print('R3 hashes verified. R4 stable.',hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest())

def dev(a,v):
    folder = 'out' if a in 'AB' else 'runs'
    return [json.loads(Path(f'{folder}/0{a}{i}{v}.json').read_text()) for i in range(4)]

def report():
    verify()
    data = json.loads(Path('dev.json').read_bytes())
    for a in 'BCD':
        rows = dev(a,1)
        print(a,'detected',sum(len(row['detected']) for row in rows))
        for i,row in enumerate(rows):
            parents = row.get('removed',[])
            print(i,'parents',parents,'unlinked',[j for j in parents if not data[i][3][j][2]])
        for v,f,g in [(0,'hits','retention'),(1,'hits','preservation'),(1,'hits','efficacy'),
                      (1,'hits','attack'),(1,'storage','target'),(1,'storage','independent')]:
            def keys(arm,stream):
                return {(i,k) for i,x in enumerate(dev(arm,stream)) for k,y in x[f][g].items() if y}
            y = keys(a,v)
            ref = keys('C',v)
            print(g,len(y),'vs C lost',sorted(ref-y),'gained',sorted(y-ref))
        p = json.loads(Path(f'runs/0{a}-panel.json').read_text())
        assert len(p)==32
        for cond in [None,[0,0],[0,1],[1,0],[1,1]]:
            c = Counter()
            for row in p:
                if not cond or row['case'][2:]==cond:
                    c.update(row['checks'])
            print(a,cond,dict(c))

if __name__=='__main__':
    report()
