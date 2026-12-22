"""Additive active-memory retrieval. No evaluation inputs or label dependencies."""
import math
import re
from collections import Counter, defaultdict
from dataclasses import replace
from src.infinito3.context_builder import _TOKEN_RE

STOP = set("the and that this these those with when what where which have has had who why how for are was were from into about can could would should you your yours our their they them his her she not but does did any its please tell some will been there than then also".split())
FIRST = re.compile(r"\b(i|my|me|mine|we|us|our|ours)\b",re.I)

def terms(s):
    return [t[:6] for t in re.findall(r'[^\W_]+',s.lower()) if len(t)>=3 and t not in STOP]

def norm(s):
    return ' '.join(s.lower().split())

class Sentences:
    def __init__(self,rows):
        self.docs=[]
        self.postings=defaultdict(list)
        total=0
        for row in rows:
            for s in re.split(r'(?<=[.!?])\s+',row.content.strip()):
                tokens=terms(s)
                if not tokens:
                    continue
                j=len(self.docs)
                self.docs.append((row,s,len(tokens),2 if FIRST.search(s) else 1))
                total+=len(tokens)
                for w,n in Counter(tokens).items():
                    self.postings[w].append((j,n))
        self.avg=total/max(len(self.docs),1)

    def ranked(self,q):
        scores=defaultdict(float)
        for w in sorted(set(terms(q))):
            hits=self.postings.get(w,())
            idf=math.log(1+(len(self.docs)-len(hits)+.5)/(len(hits)+.5))
            for j,n in hits:
                _,_,length,weight=self.docs[j]
                scores[j]+=weight*idf*n*2.2/(n+1.2*(.25+.75*length/self.avg))
        for j in sorted(scores,key=lambda j:(-scores[j],j))[:128]:
            yield self.docs[j][:2]

def cost(s):
    # Additive terms of ApproximateTokenEstimator before rounding, on disjoint lines.
    tok=_TOKEN_RE.findall(s)
    return len(tok)*1.35+(len(s)-sum(map(len,tok)))/12

def expand(builder,packet,index):
    assert packet.budget_tokens==3000
    base=packet.items
    ids={x.memory_id for x in base if x.memory_id}
    if not packet.query or packet.diagnostics.get('reason')=='forbidden_input':
        return packet,packet
    header=packet.rendered.split('\n\n[',1)[0]
    assert builder._render(header,base)==packet.rendered
    sections={x.source for x in base}
    seen={norm(x.content) for x in base}
    added=[]
    size=cost(packet.rendered)
    for rank,(row,s) in enumerate(index.ranked(packet.query)):
        if len(ids)>=48 or size>=3000:
            break
        if row.id in ids or norm(s) in seen:
            continue
        item=builder._memory_item(packet.query,replace(row,content=s),rank,128)
        if norm(item.content) in seen:
            continue
        prefix='' if item.source in sections else '\n\n['+builder._SECTION_NAMES[item.source]+']'
        inc=cost(prefix+'\n'+builder._render_item(item))
        if size+inc>3000+1e-8:
            continue
        size+=inc
        added.append(item)
        sections.add(item.source)
        ids.add(row.id)
        seen.add(norm(item.content))
    def make(limit):
        room=max(0,limit-sum(bool(x.memory_id) for x in base))
        if not added or not room:
            return packet
        items=sorted(base+added[:room],key=builder._render_order)
        rendered=builder._render(header,items)
        n=builder.token_estimator.estimate(rendered)
        assert n<=3000 and all(x in items for x in base)
        return replace(packet,items=items,rendered=rendered,estimated_tokens=n)
    return make(16),make(48)
