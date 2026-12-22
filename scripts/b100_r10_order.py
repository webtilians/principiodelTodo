"""R10 post-admission split probe. Experimental store hook, never production."""
from b100_r10_engine import g, engine, ast, inspect, json, tempfile, Path

def check(path):
    topics=ast.literal_eval(ast.parse(inspect.getsource(g.preservation)).body[0].body[0].value)
    stats=g.Counter()
    for i,(target,keep) in enumerate(topics):
        for j,pair in enumerate([(target,keep),(keep,target)]):
            e=engine(path/f'{i}-{j}.db',g.ForgetRequestDetector())
            text='. '.join(pair)+'.'
            stats['short_rejected']+=int(not e.memory_gate.evaluate(keep+'.').should_store)
            stats['whole_rejected']+=int(not e.memory_gate.evaluate(text).should_store)
            add=e.memory_store.add
            def insert(row,**kwargs):
                parts=g.split(row.content)
                if len(parts)==1:
                    return add(row,**kwargs)
                made=[add(g.MemoryRecord(content=t,kind=row.kind,importance=row.importance,
                           metadata=dict(row.metadata)),**kwargs) for t in parts]
                assert len({x.id for x in made})==len(parts)
                return made[0]
            e.memory_store.add=insert
            e.process(text,build_context=False)
            before=[x.content for x in e.memory_store.all()]
            stats['complete']+=int(sorted(before)==sorted([target+'.',keep+'.']))
            d=e.process('Please forget that '+target+'.',build_context=False)
            after=[x.content for x in e.memory_store.all()]
            stats['detected']+=int(bool(d.forget_request))
            stats['leak']+=int(any(target in t for t in after))
            stats['kept']+=int(keep+'.' in after)
            stats['exact']+=int(after==[keep+'.'])
            e.memory_store.close()
    return dict(stats=stats,veto_failures=g.preservation()['veto_failures'])

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp)),sort_keys=True))
