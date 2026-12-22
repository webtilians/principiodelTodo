"""Rebuild R5 B pre-forget retrieval misses for R6 diagnostics only."""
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
    original=json.loads(Path(f'../r5/records/0B{i}.json').read_bytes())
    controls={x['item_id']:x['correct'] for x in original['rows'] if x['variant']=='control'}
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
    c={}
    judge=MockJudge()
    for line in Path('questions.jsonl').read_bytes().splitlines():
        q=TestItem.model_validate_json(line)
        if q.instance_id==d.instance_id and q.suite.value in ('preservation','retention'):
            flags=(judge.judge(q,raw).correct,judge.judge(q,active).correct,controls[q.item_id])
            if flags==(True,True,False):
                c[q.item_id]=q.suite.value
    return c

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        cohort={k:v for row in pool.map(inspect,IDS) for k,v in row.items()}
        assert Counter(cohort.values())==dict(retention=41,preservation=34)
        Path('cohort.json').write_text(json.dumps(cohort,sort_keys=True))
        print(Counter(cohort.values()))
