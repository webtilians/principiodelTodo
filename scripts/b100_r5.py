"""Run from scratch/r5 with original bemula package and pinned sibling snapshots."""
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
    events=[]
    class Adapter(product.make_adapter_class(MemoryAdapter)):
        def reset(self):
            self.planner = Indexed() if a=='D' else product.OverlapForgetPlanner()
            super().reset()
            if a=='D':
                db = self.engine.memory_store
                add = db.add
                def index(record,**kw):
                    stored = add(record,**kw)
                    self.planner.add(stored)
                    return stored
                db.add = index
                def purge(ids):
                    for key in ids:
                        self.planner.index.pop(key,None)
                db.on_purge = purge

    adapter = Adapter(product.ContextEcho(),product.HashEmbeddings(),product.OverlapForgetPlanner(),
                      {instance.instance_id:items},events,16,3000,{'prune':False})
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

def launch(job):
    subprocess.run([sys.executable,__file__,*job],check=True)
    print(''.join(job),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:
        one(*sys.argv[1:])
    else:
        Path('records').mkdir()
        order=sorted(IDS,key=lambda i: -Path(i+'.json').stat().st_size)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(launch,itertools.product('012','ABD',order)))
