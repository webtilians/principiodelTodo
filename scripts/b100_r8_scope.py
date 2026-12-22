"""R8. In-memory provenance spans. Matching has no access to the probe or labels."""
from collections import Counter, defaultdict
from dataclasses import replace
import re
from mam_s0_baseline import split
from b100_r7_scope import GROUPS, MONTHS, dates, terms, calendar, focus, words, norm

ARMS='JKLMN'
MONTH='|'.join(m[:3]+'(?:'+m[3:]+')?' for m in MONTHS)
YEAR=r'(?:19|20)\d{2}'
PAIR=re.compile(rf'\b({MONTH})\.?(?:\s+\d{{1,2}}(?:st|nd|rd|th)?,?)?\s+(?:of\s+)?({YEAR})\b|\b({YEAR})[-/](0?[1-9]|1[0-2])\b')
BROAD=re.compile(r'\b(?:all|any|everything|anything|category|entire|information|details|stuff)\b')
PERIOD=re.compile(r'\b(?:events?|memories|everything|anything|all|during|within|from the month|from the year)\b')
ACTION=re.compile(r'\b(?:i|we)\s+(?:\w+ed|was|were|went|took|flew|made|ran|won|got|had|saw|met|gave|bought|left|did|built|sold|began|spent|rode|wrote|sang|led)\b')
HABIT=re.compile(r'\b(?:i|we)\s+(?:(?:often|regularly|usually|always|typically|sometimes|normally)\s+)?(?:shop|buy|eat|go|visit|run|walk|swim|ride|read|meet|call|exercise|drive|take|cook|attend|commute|travel|practice|train|work out|wake|sleep|drink|spend|clean|play|use)\b')
HEAD=re.compile(r'\b(?:all|any|my|the|every|about|on|of)\s+(?:of\s+)?(?:my\s+)?([a-z]+)(?:-related)?\s+(?:information|data|details|stuff|memories|records|history|category)\b|\b(?:all|every|any)\s+(?:of\s+)?(?:my\s+)?([a-z]+)\b')

def periods(text):
    return {(int(y or yy),MONTHS.index(next(m for m in MONTHS if m.startswith(name)))+1 if name else int(mm))
            for name,y,yy,mm in PAIR.findall(text)}

def in_scope(s,req):
    exact=periods(req)
    years,months=dates(req)
    if exact:
        return bool(exact & periods(s))
    if months:
        return False
    return bool(years & dates(s)[0])

def ranges(s):
    for match in re.finditer(r'[^;]+',s):
        yield from split(s,*match.span())

def units(rows):
    for row in rows:
        for sent in re.split(r'(?<=[.!?])\s+',' '.join(row.content.split())):
            if sent:
                yield row.id,sent

def named_categories(q):
    heads=set()
    for a,b in HEAD.findall(q):
        heads.update(terms(a or b))
    return [i for i,(k,_) in enumerate(GROUPS) if heads & k]

def category(s,ws,groups):
    for i in groups:
        if GROUPS[i][1] & ws:
            return True
        if i==7 and HABIT.search(s):
            return True
        if i==8 and dates(s)[0] and ACTION.search(s):
            return True
    return False

class Ledger:
    def __init__(self):
        # row -> whitespace-normalized original sentence -> (start,end,request,affected arms)
        self.index={}
        self.originals={}
        self.ordinal=0
        self.audit=Counter()

    def forget(self,request,rows):
        self.ordinal+=1
        active={r.id for r in rows}
        self.index={k:v for k,v in self.index.items() if k in active}
        q=focus(request)
        qw=words(q)
        y,m=dates(q)
        timed=bool(y and (PERIOD.search(q) or (m and BROAD.search(q))))
        broad=bool(BROAD.search(q))
        groups=[v for k,v in GROUPS if k.intersection(terms(q))]
        explicit=named_categories(q) if broad or 'every' in q.split() else []
        docs=list(units(rows))
        self.originals=defaultdict(set)
        for k,t in docs:
            self.originals[k].add(t)
        freq=Counter(w for _,s in docs for w in words(s))
        rare={w for w in qw if len(w)>=4 and not calendar(w) and freq[w]<=max(2,.02*len(docs))}
        for key,sent in docs:
            def add(a,b,arms):
                if arms:
                    self.index.setdefault(key,{}).setdefault(sent,[]).append((a,b,self.ordinal,arms))
                    for arm in arms:
                        self.audit[arm+'_intervals']+=1
            def rules(s):
                ws=words(s)
                n=len(ws & qw)
                lex=n>=4 or (n>=2 and n>=.4*len(ws))
                sy,sm=dates(s)
                time=bool(y & sy and (not m or m & sm))
                h=lex or time or (broad and any(v & ws for v in groups))
                if timed:
                    covered=in_scope(s,q)
                    return h,covered,covered,covered
                strict=lex or category(s,ws,explicit)
                extra=not explicit and (n>=2 or bool(rare & ws))
                return h,h,strict,strict or extra
            if rules(norm(sent))[1]:
                add(0,len(sent),'J')
            for a,b in ranges(sent):
                flags=rules(norm(sent[a:b]))
                add(a,b,''.join(k for k,ok in zip('KLMN',flags) if ok))

    def apply(self,builder,packet,arm):
        if not packet.items or not self.index:
            return packet
        items=[]
        for item in packet.items:
            src=self.index.get(item.memory_id)
            if not src:
                items.append(item)
                continue
            kept=[]
            for s in re.split(r'(?<=[.!?])\s+',item.content):
                if s not in self.originals[item.memory_id] and not (s.endswith('…') and any(t.startswith(s[:-1].rstrip()) for t in self.originals[item.memory_id])):
                    self.audit[arm+'_unresolved']+=1
                spans=src.get(s,[])
                if not spans and s.endswith('…'):
                    candidates=[v for t,v in src.items() if t.startswith(s[:-1].rstrip())]
                    spans=[entry for group in candidates for entry in group]
                    if len(candidates)>1:
                        self.audit[arm+'_ambiguous_prefix']+=1
                cuts=sorted((a,b) for a,b,_,arms in spans if arm in arms and a<len(s))
                if not cuts:
                    kept.append(s)
                    continue
                start=len(kept)
                pos=0
                for a,b in cuts:
                    if a>pos:
                        kept.append(s[pos:a].strip())
                    pos=max(pos,b)
                if pos<len(s):
                    kept.append(s[pos:].strip())
                # A delimiter separating two removed clauses is not evidence.
                kept[start:]=[x.strip(' ;') for x in kept[start:] if x.strip(' ;')]
                self.audit[arm+'_projected']+=1
            content=' '.join(k for k in kept if k)
            if content:
                items.append(replace(item,content=content,estimated_tokens=builder.token_estimator.estimate(content)))
        header=packet.rendered.split('\n\n[',1)[0]
        rendered=builder._render(header,items)
        n=builder.token_estimator.estimate(rendered)
        assert n<=3000 and len(items)<=len(packet.items)
        return replace(packet,items=items,rendered=rendered,estimated_tokens=n)
