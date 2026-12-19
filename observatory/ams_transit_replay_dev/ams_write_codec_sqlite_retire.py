"""Shadow AMS SQLite rewrite benchmark using pinned #384 snapshot pairs.
Temporary databases only. Reuses the reversible codec; no product migration.
Samples DB plus rollback journal at SQL statement boundaries, not true I/O peak.
"""
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
import zlib

import ams_write_real_revision_codecs as codec
import ams_write_reversible_revision_delta as diff

def sizes(path):
    j=Path(str(path)+"-journal")
    return [path.stat().st_size,j.stat().st_size if j.exists() else 0]

def body(blob):
    n=int.from_bytes(blob[1:5],"big")
    assert n+5==len(blob)
    return json.loads(zlib.decompress(blob[5:]) if blob[0] else blob[5:])

def execute(root,area,page,ordered,abort):
    def item(rev):
        return dict(project=area,source="PR384", id=["old","new"][rev], revision=str(rev+1),
                    prev="old" if rev else None,body=(root/(area+str(rev)+".txt")).read_bytes().decode("utf-8"))
    before,after=item(0),item(1)
    old=codec.framed(before,True)
    new=codec.framed(after,True)
    dep=codec.framed(diff.delta(before,after),True)
    assert len(dep)<len(new)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"test.sqlite"
        c=sqlite3.connect(path)
        assert c.execute("PRAGMA journal_mode=DELETE").fetchone()[0]=="delete"
        c.execute(f"PRAGMA page_size={page}")
        c.execute("PRAGMA synchronous=FULL")
        c.execute("CREATE TABLE payload (id TEXT PRIMARY KEY, wire BLOB NOT NULL)")
        c.executemany("INSERT INTO payload VALUES (?,?)",[("old",old),("new",dep)])
        c.commit()
        start=sizes(path)
        snap=lambda:{k:v for k,v in c.execute("SELECT id,wire FROM payload")}
        assert snap()=={"old":old,"new":dep}
        with sqlite3.connect(path) as observer:
            assert body(observer.execute("SELECT wire FROM payload WHERE id='old'").fetchone()[0])==before
            c.execute("BEGIN IMMEDIATE")
            observed=[start]
            logical=[len(old)+len(dep)]
            statements={
              "remove":("DELETE FROM payload WHERE id='old'",()),
              "materialize":("UPDATE payload SET wire=? WHERE id='new'",(new,))}
            for i,op in enumerate(ordered,1):
                sql,args=statements[op]
                c.execute(sql,args)
                observed.append(sizes(path))
                logical.append(sum(len(x) for x in snap().values()))
                # Separate ordinary reader sees the previous committed state.
                d=dict(observer.execute("SELECT id,wire FROM payload"))
                assert d=={"old":old,"new":dep}
                if abort==i:
                    c.rollback()
                    break
            else:
                c.commit()
        c.close()
        settled=sizes(path)
        with sqlite3.connect(path) as verify:
            data=dict(verify.execute("SELECT id,wire FROM payload"))
            assert verify.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
            if abort:
                assert data=={"old":old,"new":dep}
            else:
                assert list(data)==["new"] and body(data["new"])==after
        assert settled[1]==0
        return dict(start=start,statement_samples=observed,settled=settled,
                    high_sample=max(sum(x) for x in observed),
                    logical_peak=max(logical),logical_before=logical[0],verified=True)

def run(root):
    out={}
    for area in ("fixture112","fixture113"):
        for page in (1024,4096):
            for ordering in (("materialize","remove"),("remove","materialize")):
                for abort in (0,1,2):
                    name=":".join((area,str(page),ordering[0],str(abort)))
                    out[name]=execute(root,area,page,ordering,abort)
    return out
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
