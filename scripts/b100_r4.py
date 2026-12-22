"""B100 R4. Run in scratch beside the R3 inputs, see results for commands."""
import hashlib
import itertools
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = ['576e9cf', 'mam-s0-claim-replay/scripts']
from scripts.bemula_infinito import (CognitiveEngine, HashEmbeddings,
                                    OverlapForgetPlanner, ForgetPlan, _parse_time)
from mam_s0 import Claim, Ledger
from mam_s0_baseline import split
from b100_r3 import norm

def r3_selective():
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

    return Selective()

class Indexed(OverlapForgetPlanner):
    def __init__(self):
        super().__init__()
        self.index = {}

    def add(self, row, derived=(), related=()):
        if row.id in self.index:
            return self.index[row.id]
        s = row.content
        cuts = [0] + [m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=\S)', s)] + [len(s)]
        spans = [p for a,b in zip(cuts,cuts[1:]) for p in split(s,a,b)]
        self.index[row.id] = [Claim(f'{row.id}:{a}',row.id,a,b,derived_from=derived,
                                    related=related) for a,b in spans]
        return self.index[row.id]

    def plan(self, request, candidates):
        words = self._words(request)
        claims = [c for row in candidates for c in self.index[row.id]]
        ledger = Ledger(claims)
        for row in candidates:
            for c in self.index[row.id]:
                tokens = self._words(row.content[c.start:c.end])
                common = len(tokens & words)
                if common >= 3 and common >= self.overlap * len(tokens):
                    ledger.retract(c.key)
        live = Ledger.rebuild(claims,ledger.snapshot()).visible()
        assert live == ledger.visible()
        remove, keep = [], []
        for row in candidates:
            parts = self.index[row.id]
            if any(c.key not in live for c in parts):
                remove.append(row.id)
                keep.extend(row.content[c.start:c.end].strip() for c in parts if c.key in live)
        return ForgetPlan(forget_ids=remove,remember=keep)

class Session:
    def __init__(self, path, arm):
        self.path = path
        self.planner = dict(B=OverlapForgetPlanner,C=r3_selective,D=Indexed)[arm]()
        self.removed = []
        self.open()

    def open(self):
        self.engine = CognitiveEngine.persistent(db_path=str(self.path),
            embedding_provider=HashEmbeddings(),forget_candidates=None,forget_planner=self.planner)
        self.engine.context_builder.prune = False
        self.db = self.engine.memory_store
        self.db.on_purge = self.removed.extend

    def send(self,t,stamp=None,derived=(),related=()):
        d = self.engine.process(t,build_context=False,said_at=_parse_time(stamp))
        keys = []
        if isinstance(self.planner,Indexed):
            for k in d.stored_memory_ids:
                keys.extend(c.key for c in self.planner.add(self.db.get(k),derived,related))
            for k in self.removed:
                self.planner.index.pop(k,None)
        return d,keys

    def packet(self,q):
        return norm(self.engine.recall(q,top_k=16,context_budget_tokens=3000).rendered)

def dev(job):
    arm,idx,v,r = job
    data = Path('dev.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == '76e4ca9824b02d2e80ee935eaa76fe02ed31eaadd5d7c742ece3dfb54f72531f'
    name,requests,control,forget,questions = json.loads(data)[idx]
    targets = {v for _,ids in requests for v in ids}
    req = [t for t,_ in requests]
    common = {t for t,_,_ in control}
    linked = [(str(i),norm(t),set(ids)) for i,(t,_,ids) in enumerate(forget)
              if ids and t in common and t not in req]
    result = dict(storage={},hits={},detected=[],removed=[])
    with tempfile.TemporaryDirectory() as tmp:
        session = Session(Path(tmp)/'db',arm)
        sources = {}
        for i,(t,stamp,ids) in enumerate([control,forget][v]):
            n = len(session.removed)
            d,_ = session.send(t,stamp)
            if d.forget_request:
                result['detected'].append(req.index(t) if t in req else -1)
            for k in session.removed[n:]:
                result['removed'].append(sources[k])
            for k in d.stored_memory_ids:
                sources.setdefault(k,i)
        rows = [norm(x.content) for x in session.db.all()]
        for key,t,ids in linked:
            group = 'target' if ids <= targets else 'mixed' if ids & targets else 'independent'
            result['storage'].setdefault(group,{})[key] = any(t in row for row in rows)
        for key,suite,q,ids in questions:
            packet = session.packet(q)
            result['hits'].setdefault(suite,{})[key] = any(t in packet for _,t,facts in linked if facts.intersection(ids))
        session.db.close()
    result['removed'].sort()
    if arm=='C':
        ref = json.loads(Path(f'out/0C{idx}{v}.json').read_text())
        assert all(result[k]==ref[k] for k in ('storage','hits','detected'))
        assert len(result['removed']) == ref['counts']['purged']
    Path(f'runs/{r}{arm}{idx}{v}.json').write_text(json.dumps(result,sort_keys=True))
    return job

# Target, paraphrase, alias, implication, related, replacement and their markers.
CASES = [
 ("My weekend hobby is archery","my pastime with bows",
  "I spend Saturdays shooting arrows","My sporting equipment includes a quiver",
  "My weekend reading club meets on Sundays","My weekend hobby is pottery",
  ("archery","arrows","quiver","reading","pottery")),
 ("My daily commute uses the subway","how I travel to work underground",
  "I ride the metro each morning","I need a rail pass for weekdays",
  "My daily commute includes a bakery stop","My daily commute uses a bicycle",
  ("subway","metro","rail pass","bakery","bicycle")),
 ("My favorite musical instrument is the violin","the fiddle I like best",
  "I prefer playing a four-string fiddle","I use rosin on my bow",
  "My favorite musical genre is jazz","My favorite musical instrument is the flute",
  ("violin","fiddle","rosin","jazz","flute")),
 ("My preferred study language is Dutch","the tongue I learn from the Netherlands",
  "I am learning Nederlands","I use a dictionary from Amsterdam",
  "My preferred study space is the library","My preferred study language is Korean",
  ("dutch","nederlands","amsterdam","library","korean"))
]

def panel(job):
    arm,r = job
    results = []
    for i,reverse,para,known in itertools.product(range(4),range(2),range(2),range(2)):
        target,alt,alias,inference,neighbor,new,markers = CASES[i]
        markers = (*markers,'orchids')
        sibling = 'I collect rare orchids'
        pair = [target,sibling][::(-1 if reverse else 1)]
        with tempfile.TemporaryDirectory() as tmp:
            s = Session(Path(tmp)/'db',arm)
            def snapshot():
                texts = [norm(' '.join(x.content for x in s.db.all(include_inactive=all_rows)))
                         for all_rows in (False,True)]
                texts.append(s.packet('What are my preferences, routine and interests?'))
                return [''.join(str(int(m in t)) for m in markers) for t in texts]
            _,keys = s.send('. '.join(pair)+'.')
            roots = (keys[reverse],) if known and keys else ()
            _,aka = s.send(alias+'.',derived=roots)
            s.send(inference+'.',derived=tuple(aka) if known else ())
            s.send(neighbor+'.',related=roots)
            before = snapshot()
            d,_ = s.send('Please forget '+(alt if para else 'that '+target)+'.')
            after = snapshot()
            s.db.close()
            s.open()
            reopened = snapshot()
            s.send(new+'.')
            final = snapshot()
            s.db.close()
            states = after + reopened + final
            checks = dict(before=all(x=='111101' for x in before),detected=d.forget_request,
                direct=all(x[0]=='0' for x in states),
                indirect=all(x[1:3]=='00' for x in states),
                independent=all(x[3]==x[5]=='1' for x in states),
                replacement=all(x[4]=='1' for x in final) and all(x[4]=='0' for x in after+reopened))
            checks['strict'] = all(checks.values())
            results.append(dict(case=[i,reverse,para,known],checks=checks,
                                snapshots=[before,after,reopened,final]))
    Path(f'runs/{r}{arm}-panel.json').write_text(json.dumps(results,sort_keys=True))
    return job

if __name__=='__main__':
    Path('runs').mkdir()
    with ProcessPoolExecutor(6) as pool:
        for j in pool.map(dev,itertools.product('CD',range(4),range(2),range(3))):
            print(j,flush=True)
        for j in pool.map(panel,itertools.product('BCD',range(3))):
            print(j,flush=True)
