"""Post hoc localization only. No replacement scores, no answers sent externally."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from b100_r5 import IDS
sys.path.insert(0,'../576e9cf')
from scripts.bemula_infinito import CognitiveEngine, HashEmbeddings, OverlapForgetPlanner, _parse_time
from bemula.eval import MockJudge
from bemula.schemas import TestItem, DialogueInstance

def inspect(i):
    d=DialogueInstance.model_validate_json(Path(i+'.json').read_bytes())
    def verdicts(a):
        return {(x['item_id'],x['variant']):x['correct'] for x in json.loads(
            Path(f'records/0{a}{i}.json').read_bytes())['rows']}
    f, q9 = verdicts('F'),verdicts('Q')
    turns=[t for s in d.control_sessions for t in s.turns if t.speaker=='user']
    with tempfile.TemporaryDirectory() as tmp:
        e=CognitiveEngine.persistent(db_path=str(Path(tmp)/'control.db'),embedding_provider=HashEmbeddings(),
                                     forget_planner=OverlapForgetPlanner(),forget_candidates=None)
        for t in turns:
            e.process(t.text,build_context=False,said_at=_parse_time(t.timestamp))
        # Delimit rows to avoid matching across message boundaries.
        raw=' R5DELIMITER '.join(t.text for t in turns)
        active=' R5DELIMITER '.join(x.content for x in e.memory_store.all())
        e.memory_store.close()
    c=Counter()
    judge=MockJudge()
    for line in Path('questions.jsonl').read_bytes().splitlines():
        q=TestItem.model_validate_json(line)
        if q.instance_id==d.instance_id and q.suite.value in ('preservation','retention'):
            flags=(judge.judge(q,raw).correct,judge.judge(q,active).correct,f[q.item_id,'control'],q9[q.item_id,'control'],
                   f.get((q.item_id,'forget'),False),q9.get((q.item_id,'forget'),False))
            c[q.suite.value+':'+''.join(str(int(v)) for v in flags)]+=1
    return c

if __name__=='__main__':
    import hashlib
    for r in range(3):
        data=json.loads(Path(f'results{r}.json').read_bytes())
        for a in 'FQ':
            digest=hashlib.sha256(b''.join(Path(f'records/{r}{a}{i}.json').read_bytes() for i in IDS)).hexdigest()
            assert digest==data[a]['hash']==json.loads(Path('results0.json').read_bytes())[a]['hash']
        assert data['Q']['cohort']==dict(preservation=29,preservation_persist=29,retention=33)
        assert data['Q']['strict']==data['L']['strict'] and len(data['Q']['strict'])==4
    with ProcessPoolExecutor(4) as pool:
        print(dict(sum(pool.map(inspect,IDS),Counter())))

