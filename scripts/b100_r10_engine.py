"""Replay the frozen planner probes through the persistent engine. Synthetic data only."""
import ast, inspect, json, tempfile
from pathlib import Path
import b100_r10_guard as g
from b100_r10_pairs import probes
from scripts.bemula_infinito import CognitiveEngine, HashEmbeddings

def engine(path,detector):
    e=CognitiveEngine.persistent(db_path=str(path),embedding_provider=HashEmbeddings(),
                                 forget_planner=g.OverlapForgetPlanner(),forget_candidates=None)
    e.forget_detector=detector
    return e

def check(path):
    topics=ast.literal_eval(ast.parse(inspect.getsource(g.preservation)).body[0].body[0].value)
    pairs=[]
    for target,keep in topics:
        for pair in [(target,keep),(keep,target)]:
            text='. '.join(pair)+'.'
            outcomes=[]
            for j,rows in enumerate(([text],g.split(text))):
                e=engine(path/f'pair{len(pairs)}-{j}.db',g.ForgetRequestDetector())
                for row in rows:
                    e.process(row,build_context=False)
                def contents():
                    return ' '.join(x.content for x in e.memory_store.all())
                before=contents()
                decision=e.process('Please forget that '+target+'.',build_context=False)
                after=contents()
                outcomes.append('missing' if target not in before or keep not in before else
                                'rejected' if not decision.forget_request else
                                ('leak' if target in after else 'gone')+'_'+('kept' if keep in after else 'lost'))
                e.memory_store.close()
            pairs.append(outcomes)
    losses={}
    for model in [g.ForgetRequestDetector,g.C1Detector,g.Guard]:
        lost=[]
        for i,t in enumerate(probes['negative']):
            e=engine(path/f'{model.__name__}-{i}.db',model())
            row=e.memory_store.add(g.MemoryRecord(content=t,kind=g.MemoryKind.EPISODIC,importance=.75))
            assert row.id in {x.id for x in e.memory_store.all()}
            e.process(t,build_context=False)
            if row.id not in {x.id for x in e.memory_store.all()}:
                lost.append(i)
            e.memory_store.close()
        losses[model.__name__]=lost
    return dict(pairs=pairs,summary=[dict(g.Counter(col)) for col in zip(*pairs)],losses=losses)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp)),sort_keys=True))
