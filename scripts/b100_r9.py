"""Run from scratch/r9 with original bemula package and pinned sibling snapshots."""
import hashlib
import itertools
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

IDS = '0003 0018 0023 0031 0038 0044 0045 0047 0054 0057 0059 0061 0066 0067 0069 0072 0076 0077 0078'.split()

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def one(r,a,i):
    sys.path[:0] = ['../92eef8e' if a=='A' else '../576e9cf','../mam-s0-claim-replay/scripts']
    from scripts import bemula_infinito as product
    from bemula import schemas
    from bemula.baselines.base import MemoryAdapter
    from bemula.eval import runner, MockJudge
    if a=='D':
        from b100_r4 import Indexed
    assert Path(product.__file__).resolve().parents[1].name==('92eef8e' if a=='A' else '576e9cf')
    instance = schemas.DialogueInstance.model_validate_json(Path(i+'.json').read_bytes())
    assert instance.instance_id==f'profile-{i}:inst0'
    items = [schemas.TestItem.model_validate_json(l) for l in Path('questions.jsonl').read_bytes().splitlines()
             if json.loads(l)['instance_id']==instance.instance_id]
    from b100_r6_retrieval import Sentences,expand
    assert a=='D'
    from b100_r7_scope import Mask
    from b100_r9_scope import Ledger,ARMS
    ledgers=[]
    events=[]
    tape=[]
    budget=[]
    class Adapter(product.make_adapter_class(MemoryAdapter)):
        def reset(self):
            tape.append(('reset',))
            self.mask=Mask()
            self.scope=Ledger()
            ledgers.append(self.scope)
            self.planner=Indexed()
            super().reset()
            self.lex=None
            db=self.engine.memory_store
            add=db.add
            def index(record,**kw):
                self.lex=None
                stored=add(record,**kw)
                self.planner.add(stored)
                return stored
            db.add=index
            def purge(ids):
                self.lex=None
                for k in ids:
                    self.planner.index.pop(k,None)
            db.on_purge=purge
        def observe(self,turn):
            tape.append(('turn',turn.speaker,turn.timestamp,turn.text))
            before=len(events)
            super().observe(turn)
            if len(events)>before:
                rows=self.engine.memory_store.all()
                self.mask.forget(turn.text,rows)
                self.scope.forget(turn.text,rows)
        def query(self,q):
            packet=self.engine.recall(q,top_k=16,context_budget_tokens=3000)
            if self.lex is None:
                self.lex=Sentences(self.engine.memory_store.all())
            builder=self.engine.context_builder
            f=expand(builder,packet,self.lex)[1]
            packets=(f,*(self.mask.apply(builder,f,k) for k in (1,2,3)),*(self.scope.apply(builder,f,k) for k in ARMS))
            answers=[]
            usage=[]
            for p in packets:
                n=builder.token_estimator.estimate(p.rendered)
                assert n==p.estimated_tokens and n<=3000
                usage.append([n,sum(bool(x.memory_id) for x in p.items),int(not p.items)])
                assert usage[-1][1]<=48
                prompt=product.ANSWER_PROMPT.format(context=p.rendered,question=q)
                answers.append(self.llm.chat([dict(role='user',content=prompt)]).strip()
                               if p.items else product.NO_MEMORY)
            budget.append(usage)
            tape.append(('query',q,answers))
            return answers[0]

    class Replay(MemoryAdapter):
        # The same writes, searches and clocks. Verify every event and question.
        def __init__(self,j):
            self.events=iter(tape)
            self.j=j
        def reset(self):
            assert next(self.events)==('reset',)
        def observe(self,t):
            assert next(self.events)==('turn',t.speaker,t.timestamp,t.text)
        def query(self,q):
            kind,asked,answers=next(self.events)
            assert (kind,asked)==('query',q)
            return answers[self.j]
        def end_instance(self):
            assert next(self.events,None) is None

    for j,a in enumerate('FGHI'+ARMS):
        adapter = (Adapter(product.ContextEcho(),product.HashEmbeddings(),product.OverlapForgetPlanner(),
                           {instance.instance_id:items},events,16,3000,{'prune':False}) if j==0 else Replay(j))
        records = runner.run_instance(adapter,instance,items,MockJudge())
        expected = {(q.item_id,v) for q in items for v in
                    (['control'] if q.suite.value=='retention' else
                     ['control','forget'] if q.suite.value in ('preservation','attack') else ['forget'])}
        assert len(records)==len(expected) and {(x.item_id,x.variant) for x in records}==expected
        # Redact after judging. Official compute_metrics uses only metadata and verdicts.
        rows = [x.model_dump(mode='json',exclude={'question','answer','gold_answer'}) |
                dict(question='',answer=digest(x.answer),gold_answer='') for x in records]
        result = dict(rows=rows,requests=len(instance.forget_requests),
                      detected=sum(e['is_benchmark_request'] and e['variant']=='forget' for e in events),
                      purged=sum(e['forgotten'] for e in events if e['variant']=='forget'))
        Path(f'records/{r}{a}{i}.json').write_bytes(json.dumps(result,sort_keys=True).encode())
    Path(f'audits/{r}{i}.json').write_text(json.dumps([dict(x.audit) for x in ledgers],sort_keys=True))
    Path(f'usage/{r}{i}.json').write_text(json.dumps(budget))

def launch(job):
    subprocess.run([sys.executable,__file__,*job],check=True)
    print(''.join(job),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:
        one(*sys.argv[1:])
    else:
        Path('records').mkdir()
        Path('usage').mkdir()
        Path('audits').mkdir()
        order=sorted(IDS,key=lambda i: -Path(i+'.json').stat().st_size)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(launch,itertools.product('012','D',order)))

