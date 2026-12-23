from collections import Counter
import json
from pathlib import Path
import sqlite3
import tempfile

SETUP="""
CREATE TABLE epoch(s TEXT PRIMARY KEY, n INT NOT NULL);
INSERT INTO epoch VALUES('*',0),('A',0),('B',0);
CREATE TABLE claim(id TEXT PRIMARY KEY, s TEXT NOT NULL CHECK(s IN ('A','B')),
 value TEXT NOT NULL, body TEXT NOT NULL, allowed INT NOT NULL CHECK(allowed IN (0,1)));
CREATE INDEX scope_idx ON claim(s,allowed);
CREATE TRIGGER i AFTER INSERT ON claim BEGIN
 UPDATE epoch SET n=n+1 WHERE s IN ('*',new.s);
END;
CREATE TRIGGER d AFTER DELETE ON claim BEGIN
 UPDATE epoch SET n=n+1 WHERE s IN ('*',old.s);
END;
CREATE TRIGGER u AFTER UPDATE ON claim BEGIN
 UPDATE epoch SET n=n+1 WHERE s IN ('*',old.s,new.s);
END;
"""
QUERIES={
 'insert':'INSERT INTO claim VALUES(?,?,?,?,1)',
 'delete':'DELETE FROM claim WHERE id=?',
}

def epoch(r):
    vals=dict(r.execute("SELECT s,n FROM epoch WHERE s IN ('A','*')"))
    return [vals['A'],vals['*']]

def witnesses(r):
    return [list(row) for row in r.execute("SELECT id,value,body FROM claim WHERE s='A' AND allowed=1 ORDER BY id LIMIT 2")]

def census(r):
    return sorted(v for (v,) in r.execute("SELECT DISTINCT value FROM claim WHERE s='A' AND allowed=1"))

def local_snapshot(r):
    r.execute('BEGIN')
    result=(epoch(r), witnesses(r), census(r))
    r.commit()
    return result

def valid(batch, values):
    ids=[row[0] for row in batch]
    assert len(set(ids))==len(ids)<=2
    return sorted({row[1] for row in batch})==values and len(json.dumps(batch,separators=(',',':')).encode())<=320

def measure(case,rev):
    with tempfile.TemporaryDirectory() as td:
        fp=str(Path(td)/'test.sqlite')
        with sqlite3.connect(fp,isolation_level=None) as w, sqlite3.connect(fp,isolation_level=None) as r:
            assert w.execute("PRAGMA journal_mode=WAL").fetchone()[0]=='wal'
            w.executescript(SETUP)
            base=[('x','A','blue','original'),('y','B','green','other')]
            w.executemany(QUERIES['insert'],base[::-1] if rev else base)
            r.execute('BEGIN')
            old_e,old_w=epoch(r),witnesses(r)
            w.execute('BEGIN IMMEDIATE')
            for verb,*args in case['ops']:
                if verb=='update':
                    rid,*cols=args
                    w.execute('UPDATE claim SET s=?,value=?,body=?,allowed=? WHERE id=?',(*cols,rid))
                else: w.execute(QUERIES[verb],args)
            w.commit() if case['commit'] else w.rollback()
            old_c=census(r)
            assert epoch(r)==old_e and witnesses(r)==old_w and valid(old_w,old_c)
            r.commit()
            new_e,new_w,new_c=local_snapshot(r)
            assert new_w==case['after'] and valid(new_w,new_c)
            stale_witness=any(row not in new_w for row in old_w)
            ret={
                'value_only': 'accept' if valid(old_w,new_c) else 'retry',
                'global_epoch': 'accept' if old_e[1]==new_e[1] else 'retry',
                'scope_epoch': 'accept' if old_e[0]==new_e[0] else 'retry',
            }
            retry_ok=None
            if ret['scope_epoch']=='retry':
                re, rw, rc = local_snapshot(r)
                retry_ok=(re==new_e and rw==case['after'] and valid(rw,rc))
            return dict(decisions=ret,gold='retry' if case['changed'] else 'accept',
                        stale_witness=stale_witness,retry_ok=retry_ok,epochs=[old_e,new_e],old=old_w,fresh=new_w)
bank=json.loads(Path(__file__).with_name('bank.json').read_text())
counts={}
trace=[]
for c in bank:
    out=measure(c,False)
    assert out==measure(c,True)
    trace.append(dict(case=c['case'],**out))
    for arm,result in out['decisions'].items():
        counts.setdefault(arm,Counter()).update(dict(n=1,exact=result==out['gold'],
          old_revision_accepted=result=='accept' and out['gold']=='retry',
          stale_witness_accepted=result=='accept' and out['stale_witness'],
          needless_retry=result=='retry' and out['gold']=='accept'))
gate=counts['scope_epoch']['exact']==len(bank) and all(t['retry_ok'] for t in trace if t['gold']=='retry')
print(json.dumps(dict(sqlite=sqlite3.sqlite_version,physical_order_checks=len(bank)*2,counts=counts,passed_dev_gate=gate,trace=trace),indent=2))
