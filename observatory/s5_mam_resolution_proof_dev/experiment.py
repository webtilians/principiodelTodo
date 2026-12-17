from collections import Counter
import json,re,sqlite3,sys
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).parent
cp=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'s5_mam_completeness_dev'/'experiment.py'
env={}
exec(cp.read_text().split('\ncases=',1)[0],env)
candidate={'event':'v2','turn':1}
prior={'event':'v1','turn':0}
s={'re':re,'v':SimpleNamespace(apply=lambda state,answer:candidate,references=lambda state:[candidate]),'ref':SimpleNamespace(strict=lambda a:{"signal":"target:v2"})}
exec((root/'gate_snapshot.py').read_text(),s)

def lexical(text):
    state={'history':['Cedar',text],'proof':prior,'pending':[prior,candidate],'current':'v1'}
    picked=s['transition'](state,'forced_grounded_target')
    return state['journal'][-1]['action']=='resolve' and picked==candidate

def permission(ledger):
    grants=set()
    for issuer,scope,subject,old,new,mode,eff,clause,verified in ledger:
        if (issuer in {'dispatcher-a','dispatcher-b'} and scope=='handover7' and subject=='room'
                and old=='v1' and mode=='replace' and eff<=8 and verified and clause==1):
            grants.add(new)
    return grants=={'v2'}

def census(supersedes,reverse):
    db=sqlite3.connect(':memory:')
    db.executescript(env['SCHEMA'])
    rows=[('v1','S',1,1,'Cedar',None,1),('v2','S',2,2,'Cobalt','v1' if supersedes else None,1)]
    db.executemany('INSERT INTO claims VALUES(?,?,?,?,?,?,?)',rows[::-1] if reverse else rows)
    found=[i for (i,) in db.execute(f"WITH e AS ({env['ELIGIBLE']}) SELECT id FROM ({env['ACTIVE']}) ORDER BY id")]
    assert db.execute('SELECT count(*) FROM claims').fetchone()==(2,)
    db.close()
    return found

totals={a:Counter() for a in ('whole','clause','proof')}
trace=[]
for ident,text,clause,ledger,gold in json.loads((root/'bank.json').read_text()):
    assert clause in text and ('Cobalt' in clause or 'Cobalto' in clause)
    decisions={'whole':lexical(text),'clause':lexical(clause),'proof':permission(ledger)}
    outcomes={}
    for arm,auth in decisions.items():
        seen=census(auth,False)
        assert census(auth,True)==seen
        exact=seen==(['v2'] if gold else ['v1','v2'])
        totals[arm].update(dict(n=1,exact=exact,hidden_old=not gold and 'v1' not in seen,
                               delayed_replacement=gold and 'v1' in seen))
        outcomes[arm]=seen
    trace.append(dict(case=ident,expected_retire=gold,active=outcomes))
g=totals['proof']
print(json.dumps(dict(counts=totals,passed_dev_gate=g['exact']==g['n'],trace=trace),indent=2))
