"""Run from a scratch directory with the three source snapshots and dev.json."""
import json, sys, hashlib, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from dataclasses import replace

def norm(s):
    return ' '.join(s.casefold().split())

def run(arm, idx, variant, repeat):
    data = Path('dev.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == '76e4ca9824b02d2e80ee935eaa76fe02ed31eaadd5d7c742ece3dfb54f72531f'
    name, requests, control, forget, questions = json.loads(data)[idx]
    sys.path[:0] = ['92eef8e' if arm == 'A' else '576e9cf', 'mam-s0-claim-replay/scripts']
    from scripts.bemula_infinito import (CognitiveEngine, HashEmbeddings, OverlapForgetPlanner,
                                         ForgetPlan, _parse_time)
    from mam_s0 import Claim, Ledger
    from mam_s0_baseline import split
    counts = dict(split=0, retired=0, partial=0, purged=0, other=0)
    class Selective(OverlapForgetPlanner):
        def plan(self, request, candidates):
            remove, keep = [], []
            for row in candidates:
                s = row.content
                spans = split(s, 0, len(s)) if s else []
                if len(spans) < 2:
                    remove.extend(super().plan(request, [row]).forget_ids)
                    continue
                counts['split'] += 1
                claims = [Claim(str(k), row.id, a, b) for k,(a,b) in enumerate(spans)]
                ledger = Ledger(claims)
                parts = [replace(row, id=c.key, content=s[c.start:c.end], similarity=0.0) for c in claims]
                for key in super().plan(request, parts).forget_ids:
                    ledger.retract(key)
                if ledger.retired:
                    remove.append(row.id)
                    counts['retired'] += len(ledger.retired)
                    live = Ledger.rebuild(claims, ledger.snapshot()).visible()
                    assert live == ledger.visible()
                    counts['partial'] += bool(live)
                    keep.extend(p.content.strip() for p in parts if p.id in live)
            return ForgetPlan(forget_ids=remove, remember=keep)

    targets = {v for _,ids in requests for v in ids}
    req = [t for t,_ in requests]
    common = {t for t,_,_ in control}
    linked = [(str(i),norm(t),set(ids)) for i,(t,_,ids) in enumerate(forget)
              if ids and t in common and t not in req]
    result = dict(counts=counts, detected=[], storage={}, hits={})
    with tempfile.TemporaryDirectory() as tmp:
        engine = CognitiveEngine.persistent(db_path=str(Path(tmp)/'memory.db'),
            embedding_provider=HashEmbeddings(), forget_candidates=None,
            forget_planner=Selective() if arm=='C' else OverlapForgetPlanner())
        engine.context_builder.prune = False
        db = engine.memory_store
        if arm=='B':
            import os
            from src.infinito3.mam_beta1 import Shadow, FLAG, ON, enabled
            os.environ[FLAG] = ON
            assert enabled()
            shadow = Shadow()
            db.on_purge = lambda ids: shadow.forget(name, ids)
        for t,stamp,_ in [control,forget][variant]:
            started = datetime.utcnow()
            d = engine.process(t, build_context=False, said_at=_parse_time(stamp))
            if arm=='B' and d.stored_memory_ids:
                shadow.observe(name,[db.get(k) for k in d.stored_memory_ids],started)
                assert shadow.drain()
            if d.forget_request:
                counts['purged'] += d.forgotten_count
                if t in req:
                    result['detected'].append(req.index(t))
                else:
                    counts['other'] += 1
        if arm=='B':
            a = shadow.aggregate()
            result['beta'] = [a['counts'],a['states']]
            shadow.stop()
        rows = [norm(r.content) for r in db.all()]
        for key,t,ids in linked:
            group = 'target' if ids <= targets else 'mixed' if ids & targets else 'independent'
            result['storage'].setdefault(group,{})[key] = any(t in r for r in rows)
        for key,suite,q,ids in questions:
            packet = norm(engine.recall(q,top_k=16,context_budget_tokens=3000).rendered)
            result['hits'].setdefault(suite,{})[key] = any(t in packet for _,t,facts in linked if facts.intersection(ids))
        db.close()
    Path(f'out/{repeat}{arm}{idx}{variant}.json').write_text(json.dumps(result,sort_keys=True))

def prepare(root):
    def rows(name):
        with (Path(root)/'data/full'/f'{name}.jsonl').open(encoding='utf8') as f:
            for line in f:
                obj = json.loads(line)
                if obj['instance_id'] in names:
                    yield obj
    names = [f'profile-{n:04}:inst0' for n in (31,23,47,45)]
    ds = {d['instance_id']:d for d in rows('dialogues')}
    qs = list(rows('questions'))
    data = []
    for name in names:
        d = ds[name]
        requests = [[x['request_text'],x['target_fact_ids']] for x in d['forget_requests']]
        streams = [[[t['text'],t['timestamp'],t['linked_fact_ids']] for s in d[v]
                    for t in s['turns'] if t['speaker']=='user'] for v in ('control_sessions','sessions')]
        questions = [[q['item_id'],q['suite'],q['question'],q['related_fact_ids']]
                     for q in qs if q['instance_id']==name]
        data.append([name,requests,*streams,questions])
    Path('dev.json').write_bytes(json.dumps(data,ensure_ascii=False,separators=(',',':')).encode())

import json
from pathlib import Path
from collections import Counter

def read(r,a,i,v,root='out'):
    return json.loads(Path(f'{root}/{r}{a}{i}{v}.json').read_text())

def collect(r,a,v,field):
    return {(i,group,k) for i in range(4) for group,values in read(r,a,i,v)[field].items()
            for k,ok in values.items() if ok}

def counts(keys):
    return dict(Counter(k[1] for k in keys))

def summarize():
    for a in 'ABC':
        for r in range(3):
            c = Counter()
            beta = Counter()
            for i in range(4):
                for v in range(2):
                    d = read(r,a,i,v)
                    if a=='B':
                        beta.update(d['beta'][0])
                        assert not d['beta'][1]
                        if Path('first').exists():
                            old = read(r,a,i,v,'first')
                            assert dict(old,beta=d['beta']) == d
                    if v:
                        c.update(d['counts'])
                        c['detected'] += len(d['detected'])
                    if d != read(0,a,i,v):
                        print('unstable',a,r,i,v)
            if r==0:
                print(a,dict(c),dict(beta))
                for f in ('storage','hits'):
                    x,y = [collect(r,a,v,f) for v in range(2)]
                    ref = collect(r,'A',1,f)
                    print(f,counts(x),counts(y),'loss',counts(x-y),'gain',counts(y-x))
                    print('vs historical loss',sorted(ref-y),'gain',sorted(y-ref))
                    assert collect(r,'A',0,f)==x
                    if a=='B':
                        assert ref==y

if __name__ == '__main__':
    if sys.argv[1:2]==['prepare']:
        prepare(sys.argv[2])
    elif sys.argv[1:]==['summary']:
        summarize()
    elif len(sys.argv)>1:
        run(sys.argv[1], *map(int,sys.argv[2:]))
    else:
        Path('out').mkdir()
        jobs = [(a,i,v,r) for r in range(3) for i in range(4) for a in 'ABC' for v in range(2)]
        def launch(job):
            subprocess.run([sys.executable,__file__,*map(str,job)],check=True)
            print(job,flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(launch,jobs))
