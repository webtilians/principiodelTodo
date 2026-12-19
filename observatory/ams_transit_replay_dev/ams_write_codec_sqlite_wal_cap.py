"""Shadow AMS: SQLite WAL + database page limit, no real disk exhaustion.
Two pinned #384 pairs from ams_write_codec_transfer_mam_files.py.
Temporary databases only; the journal is outside max_page_count.
"""
from pathlib import Path
from contextlib import closing
import tempfile
import json
import sqlite3
import sys
import ams_write_codec_sqlite_retire as prior
import ams_write_real_revision_codecs as codec
import ams_write_reversible_revision_delta as diff

def setup(root,area,page,order,limited):
    def item(rev):
        return dict(project=area,source="PR384", id=["old","new"][rev], revision=str(rev+1),
                    prev="old" if rev else None,body=(root/(area+str(rev)+".txt")).read_bytes().decode("utf-8"))
    before,after=item(0),item(1)
    old=codec.framed(before,True)
    new=codec.framed(after,True)
    dep=codec.framed(diff.delta(before,after),True)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/"test.sqlite"
        wal=Path(str(p)+"-wal")
        read=lambda db:dict(db.execute("SELECT id,wire FROM payload"))
        with closing(sqlite3.connect(p)) as writer:
            writer.execute(f"PRAGMA page_size={page}")
            assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0]=="wal"
            writer.execute("PRAGMA synchronous=FULL")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("CREATE TABLE payload (id TEXT PRIMARY KEY, wire BLOB NOT NULL)")
            writer.executemany("INSERT INTO payload VALUES (?,?)",[("old",old),("new",dep)])
            writer.commit()
            assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]==0
            initial=p.stat().st_size
            n=writer.execute("PRAGMA page_count").fetchone()[0]
            assert n*page==initial and wal.stat().st_size==0
            if limited:
                assert writer.execute(f"PRAGMA max_page_count={n}").fetchone()[0]==n
            with closing(sqlite3.connect(p)) as observer:
                observer.execute("BEGIN")
                assert read(observer)=={"old":old,"new":dep}
                status="committed"
                updates={
                  "remove":("DELETE FROM payload WHERE id='old'",()),
                  "materialize":("UPDATE payload SET wire=? WHERE id='new'",(new,))}
                try:
                    writer.execute("BEGIN IMMEDIATE")
                    for op in order:
                        sql,args=updates[op]
                        writer.execute(sql,args)
                        assert read(observer)=={"old":old,"new":dep}
                    writer.commit()
                except sqlite3.DatabaseError as exc:
                    if exc.sqlite_errorcode!=sqlite3.SQLITE_FULL:raise
                    status="full"
                    writer.rollback()
                blocked=writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                under_reader=[p.stat().st_size,wal.stat().st_size]
                assert read(observer)=={"old":old,"new":dep}
                observer.rollback()
            complete=writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            assert complete==(0,0,0) and wal.stat().st_size==0
            settled=p.stat().st_size
            assert writer.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
            result=read(writer)
            if status=="full":assert result=={"old":old,"new":dep}
            else:assert list(result)==["new"] and prior.body(result["new"])==after
            if limited:assert settled<=initial
        return dict(status=status,start=initial,under_reader=under_reader,
                    checkpoint_with_reader=blocked,settled=settled)

def run(root):
    return {f"{area}:{page}:{order[0]}:{limited}":setup(root,area,page,order,limited)
            for area in ("fixture112","fixture113") for page in (1024,4096)
            for order in (("materialize","remove"),("remove","materialize"))
            for limited in (False,True)}

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
