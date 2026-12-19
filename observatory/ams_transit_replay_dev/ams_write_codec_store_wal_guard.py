"""Shadow AMS: WAL backlog from a reader of actual pinned memory schema.
Pinned store 55d810d; use its source on PYTHONPATH. Same #384 fixture113 pair.
Temporary databases and a separate experimental table; no production migration.
"""
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore,HashEmbeddingProvider
from infinito3.types import MemoryRecord,MemoryKind
import ams_write_real_revision_codecs as codec
import ams_write_reversible_revision_delta as diff
from ams_write_codec_sqlite_retire import body

def run(root,strict):
    def item(rev):
        return dict(project="fixture113",source="PR384", id=["old","new"][rev], revision=str(rev+1),
                    prev="old" if rev else None,body=(root/("fixture"+str(rev)+".txt")).read_bytes().decode("utf-8"))
    before,after=item(0),item(1)
    old=codec.framed(before,True)
    new=codec.framed(after,True)
    dep=codec.framed(diff.delta(before,after),True)
    assert len(dep)<len(new)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"test.sqlite"
        wal=Path(str(path)+"-wal")
        store=SQLiteCognitiveMemoryStore(str(path),HashEmbeddingProvider(dimensions=128))
        with closing(store._conn) as w, closing(sqlite3.connect(path)) as read:
            profile={pr:w.execute("PRAGMA "+pr).fetchone()[0] for pr in
                     ("journal_mode","secure_delete","page_size","synchronous","wal_autocheckpoint")}
            assert profile["journal_mode"]=="wal"
            store.add(MemoryRecord("synthetic normal memory",MemoryKind.USER_MODEL,0.5,
                                    confidence=0.5,created_at=datetime(2026,1,1)),alone=True)
            w.execute("CREATE TABLE shadow_payload (g INTEGER, version INTEGER, wire BLOB, PRIMARY KEY(g,version))")
            for g in range(6):
                w.executemany("INSERT INTO shadow_payload VALUES (?,?,?)",[(g,0,old),(g,1,dep)])
            w.commit()
            assert tuple(w.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())==(0,0,0)
            read.execute("BEGIN")
            original=read.execute("SELECT id, content FROM memories").fetchall()
            assert len(original)==1
            initial_state=tuple(w.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone())
            assert initial_state==(0,0,0)
            samples=[]
            deferred=[]
            def rewrite(g):
                with w:
                    w.execute("DELETE FROM shadow_payload WHERE g=? AND version=0",(g,))
                    w.execute("UPDATE shadow_payload SET wire=? WHERE g=? AND version=1",(new,g))
                assert read.execute("SELECT id, content FROM memories").fetchall()==original
            for g in range(6):
                _,frames,checkpointed=w.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                if strict and frames>checkpointed:
                    deferred.append(g)
                    continue
                rewrite(g)
                samples.append(wal.stat().st_size)
            observed=tuple(w.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone())
            assert observed[1]>observed[2]
            while_reader=w.execute("SELECT COUNT(*) FROM shadow_payload").fetchone()[0]
            read.rollback()
            assert tuple(w.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())==(0,0,0)
            for g in deferred:
                # Finish the same authorized test data after releasing the reader.
                rewrite(g)
                w.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            got=[(row[0],row[1],body(row[2])) for row in w.execute("SELECT * FROM shadow_payload ORDER BY g")]
            assert got==[(g,1,after) for g in range(6)]
            assert w.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
            assert tuple(w.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())==(0,0,0)
            assert wal.stat().st_size==0
            return dict(profile=profile,initial_checkpoint=initial_state,observed=observed,
                        peak_while_reader=max(samples),while_reader=while_reader,
                        deferred=len(deferred),retired=6-len(deferred),verified=len(got))
if __name__=="__main__":
    root=Path(sys.argv[1])
    print(json.dumps({arm:run(root,arm=="guard") for arm in ("plain","guard")},sort_keys=True))
