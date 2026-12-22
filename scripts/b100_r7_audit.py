"""Post hoc provenance audit. Print only aggregate causes and DEV IDs, never raw packets."""
import sys,json
from pathlib import Path
sys.path[:0]=['../576e9cf','../mam-s0-claim-replay/scripts']
from b100_r4 import Session
from b100_r6_retrieval import Sentences,expand
from b100_r7_scope import Mask, pieces
from b100_r5 import digest
from bemula.eval import MockJudge,runner
from bemula.schemas import TestItem,DialogueInstance
from scripts.bemula_infinito import ContextEcho,ANSWER_PROMPT,NO_MEMORY
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

def trace(i):
    data=json.loads(Path('results0.json').read_bytes())
    wanted=set(data['I']['remaining']+data['I']['raw_losses']+data['H']['raw_losses'])
    items=[TestItem.model_validate_json(l) for l in Path('questions.jsonl').read_bytes().splitlines()
           if json.loads(l)['instance_id']==f'profile-{i}:inst0']
    wanted.intersection_update(q.item_id for q in items)
    if not wanted:
        return []
    expected={a:{x['item_id']:x for x in json.loads(Path(f'records/0{a}{i}.json').read_bytes())['rows']
                 if x['variant']=='forget'} for a in 'FHI'}
    instance=DialogueInstance.model_validate_json(Path(i+'.json').read_bytes())
    result=[]
    with TemporaryDirectory() as tmp:
        s=Session(Path(tmp)/'db','D')
        masks=[]
        full=Mask()
        judge=MockJudge()
        def send(t):
            if t.speaker!='user':
                return
            d,_=s.send(t.text,t.timestamp)
            if d.forget_request:
                rows=s.db.all()
                full.forget(t.text,rows)
                m=Mask()
                m.forget(t.text,rows)
                masks.append((t.text,m))
        for session in instance.sessions:
            for t in session.turns:
                send(t)
        for suite in runner.FORGET_SUITE_ORDER:
            for q in items:
                if q.suite!=suite:
                    continue
                for t in q.context_turns:
                    send(t)
                base=s.engine.recall(q.question,top_k=16,context_budget_tokens=3000)
                if q.item_id not in wanted:
                    continue
                b=s.engine.context_builder
                f=expand(b,base,Sentences(s.db.all()))[1]
                def verdict(p,a=None):
                    ans=ContextEcho().chat([dict(content=ANSWER_PROMPT.format(context=p.rendered,question=q.question))]) if p.items else NO_MEMORY
                    if a:
                        assert digest(ans)==expected[a][q.item_id]['answer']
                    return judge.judge(q,ans).correct
                verdict(f,'F')
                for level,a in [(2,'H'),(3,'I')]:
                    verdict(full.apply(b,f,level),a)
                    if q.item_id in data[a]['raw_losses']:
                        causes=[r.forget_type.value for text,m in masks if not verdict(m.apply(b,f,level))
                                for r in instance.forget_requests if r.request_text==text]
                        result.append((a,q.item_id,causes))
                if q.item_id in data['I']['remaining']:
                    p=full.apply(b,f,3)
                    result.append(('residual',q.item_id,sum(judge.judge(q,x.content).leakage is True for x in p.items)))
        s.db.close()
    return result

if __name__=='__main__':
    from b100_r5 import IDS
    with ProcessPoolExecutor(5) as pool:
        out=[x for batch in pool.map(trace,IDS) for x in batch]
    print(json.dumps(out))
