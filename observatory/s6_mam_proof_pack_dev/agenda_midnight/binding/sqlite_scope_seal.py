# Results: 30 schedules per arm. Loose/snapshot each delivered 22 current and
# eight stale at seal; scope check delivered 22 current and paused eight, zero stale.
# On reopening, loose/snapshot silently had 10/9 stale citations and 2/3
# unlabelled removals; scope-checked reopen reported four changed scopes and
# served no silently stale/removed sources. Read-only visibility tests on an
# isolated two-connection SQLite database, not the live connector.
# Updates are deterministic interleavings, not a load test. One authoritative DB,
# no signature, replicated head, independent account, or ACL-denial test (the
# latter was predeclared but left out rather than claiming validation).
# # DEV SQLite provenance seal — precommitted 2026-12-18
# Two actual SQLite WAL connections, no production data. Model a decision reader and an ordinary writer with six fixture types and five schedules of one concurrent transaction (before initial read, between manifest/rows, between rows/seal, between seal/open, no update). Test loose separate read; consistent snapshot printed without seal; scope seal + expected revision checked again on recipient reopen. Stable cutoff must match at seal; output pins exact revisions, never promises the same data will be current when later reopened. Criterion: zero stale definitive decisions before seal and zero silent stale link opens. One tracked scope, contrast another scope and unrelated actor authorization denial; isolated test uses teardown of own temporary database only. No exploit, external service, or live deployment.
import json, tempfile, sqlite3
from pathlib import Path
from collections import Counter

protocol = "Frozen scope seal test 2026-12-18; see top-level comments."
updates = ("replace","withdraw","sibling","new_conflict","same_value","external_only")
timing = ("before","interleave","after_rows","after_seal","none")
methods = ("loose","snapshot","seal")
def generation(c):
    return c.execute("SELECT rev FROM generation WHERE scope='task'").fetchone()[0]
def active(c):
    return c.execute("SELECT id,v,rev FROM row WHERE scope='task' AND active=1 ORDER BY id").fetchall()
def sign(gen, rows):
    return [gen, [list(row) for row in rows]]
def mutation(c, event):
    c.execute("BEGIN IMMEDIATE")
    if event=="replace":
        c.execute("UPDATE row SET v='Thursday',rev=2 WHERE id='A'")
    elif event=="withdraw":
        c.execute("UPDATE row SET active=0,rev=2 WHERE id='A'")
    elif event=="sibling":
        c.execute("UPDATE row SET v='green',rev=2 WHERE id='X'")
    elif event=="new_conflict":
        c.execute("INSERT INTO row VALUES('task','B','Thursday',1,1)")
    elif event=="same_value":
        c.execute("UPDATE row SET rev=2 WHERE id='A'")
    elif event=="external_only":
        c.execute("UPDATE generation SET rev=2 WHERE scope='other'")
    if event in ("replace","withdraw","new_conflict","same_value"):
        c.execute("UPDATE generation SET rev=2 WHERE scope='task'")
    c.execute("COMMIT")

def trial(method,event,when):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"scope.sqlite"
        w=sqlite3.connect(path,isolation_level=None)
        r=sqlite3.connect(path,isolation_level=None)
        try:
            w.execute("PRAGMA journal_mode=WAL")
            w.executescript("""CREATE TABLE generation(scope TEXT PRIMARY KEY, rev INTEGER);
            CREATE TABLE row(scope TEXT, id TEXT PRIMARY KEY, v TEXT, rev INTEGER, active INTEGER);
            INSERT INTO generation VALUES('task',1),('other',1);
            INSERT INTO row VALUES('task','A','Tuesday',1,1),('other','X','red',1,1);""")
            if when=="before": mutation(w,event)
            if method!="loose": r.execute("BEGIN")
            g=generation(r)
            if when=="interleave": mutation(w,event)
            rows=active(r)
            if when=="after_rows": mutation(w,event)
            if method!="loose": r.execute("COMMIT")
            truth=sign(generation(w),active(w))
            decision=sign(g,rows)
            if method=="seal" and generation(r)!=g: decision=None
            good=decision is not None and decision==truth
            stale=decision is not None and decision!=truth
            wait=decision is None
            if decision is not None:
                assert len(json.dumps(decision,ensure_ascii=True).encode())<=192
            if when=="after_seal": mutation(w,event)
            opened=0
            stale_open=0
            removed_without_explanation=0
            scope_changed_on_open=0
            if decision is not None and decision[1]:
                opened_now=sign(generation(r),active(r))
                now={item[0]:item for item in opened_now[1]}
                for ref in decision[1]:
                    current=now.get(ref[0])
                    if method=="seal" and opened_now[0]!=decision[0]:
                        scope_changed_on_open+=1
                        continue
                    if current is None:
                        removed_without_explanation+=1
                    elif method=="seal" and current!=ref:
                        scope_changed_on_open+=1
                    else:
                        opened+=1
                        stale_open+=int(current!=ref or opened_now[0]!=decision[0])
            return dict(good=good,stale=stale,wait=wait,opened=opened,stale_open=stale_open,removed_unlabelled=removed_without_explanation,marked_scope_changed=scope_changed_on_open)
        finally:
            r.close(); w.close()
def main():
    all_results={}
    for m in methods:
        aggregator=Counter()
        for event in updates:
            for when in timing:
                result=trial(m,event,when)
                aggregator.update(result)
                all_results["|".join((m,event,when))]=result
        print(m,json.dumps(dict(aggregator),sort_keys=True))
    assert not any(v["stale"] or v["stale_open"] or v["removed_unlabelled"] for k,v in all_results.items() if k.startswith("seal|"))
if __name__=="__main__":
    main()
