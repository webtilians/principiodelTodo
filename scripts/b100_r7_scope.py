"""Temporary read-only sentence masks. No question text or evaluator metadata."""
from collections import Counter, defaultdict
from dataclasses import replace
import re
from b100_r6_retrieval import terms, norm, FIRST

SKIP=set(terms("""forget delete remove wipe clear erase store retain remember remembering
saved records information anything everything category details about personal private
anywhere completely now old new anymore please request appreciate stop longer need
want keeping keep stored retain memory memories right update stuff data much trouble
thanks mind last thing make gone let shouldn don't only too"""))
MONTHS="january february march april may june july august september october november december".split()
FAMILIES = [
("address location residence",
 "address location live living street road apartment postal postcode zipcode neighborhood neighbourhood district resident residence moved mail mailing house flat suburb home avenue boulevard building lane"),
("health medical",
 "health medical doctor clinic therapy therapist surgery illness condition medication prescription pain allergy allergic diabetes injury hospital diagnosed diagnosis treatment blood pressure dentist asthma patient anxiety mental medicine disease diet physiotherapy"),
("preference preferences likes",
 "prefer preference favorite favourite like dislike enjoy love hate choose rather avoid taste fond usually"),
("career employment occupation job professional",
 "career employment professional work working employer company job role office title salary wage manager director engineer developer designer consultant teacher professor nurse analyst business industry firm reporter journalist reporting practice lawyer client freelance promotion hired team position occupation employed"),
("education academic schooling",
 "education academic study studied studying graduate graduated college school university course degree diploma certificate certification master bachelor major training campus student class taught doctorate phd thesis exam learning"),
("relationship family",
 "relationship family married marriage husband wife partner boyfriend girlfriend parent mother father daughter son children child sibling brother sister divorced engaged dating spouse wedding relative cousin fiance friend"),
("finance financial money",
 "financial finance bank savings saving money fund account income invest investment loan debt retirement mortgage payment credit salary wage budget currency pension insurance tax rent pay contribution card stock deposit asset portfolio"),
("routine habit schedule",
 "routine habit schedule every morning evening night daily weekly monthly commute usually regularly weekday weekend always often gym breakfast lunch dinner sleep wake walk running train monday tuesday wednesday thursday friday saturday sunday"),
("events event activities trips",
 "event happened visit visited travel traveled travelled trip attended joined participated went vacation holiday workshop conference race purchase bought celebrated celebration moved relocation organized tournament festival weekend concert class wedding ran completed competed"),
("hobby hobbies leisure",
 "hobby hobbies leisure play collect practice enjoy love ride bike cycle cycling photography music read reading sport hiking climb cooking fishing painting running game team football garden dance art guitar swim yoga fan watch follow"),
("social friends friendship community",
 "social friend friendship closest meet member meetup club group association volunteer community neighbour neighbor colleague classmate team network regular gathering join buddy society")
]
GROUPS=[(set(terms(k)),set(terms(v))) for k,v in FAMILIES]
PERSONAL=re.compile(r"\b(?:i|we)\s+(?:am|was|have|had|do|did|go|went|use|take|spend|make|attend|used|started|visit|visited|begin|began|started|worked|help|meet|met|learn|own|belong|train)\b",re.I)

def pieces(text):
    return [s for s in re.split(r'(?<=[.!?])\s+',norm(text)) if s]

def words(s):
    return set(terms(s))-SKIP

def dates(s):
    years=set(re.findall(r'\b(?:19|20)\d{2}\b',s))
    months={i for i,m in enumerate(MONTHS,1) if re.search(r'\b'+m[:3]+r'(?:'+m[3:]+r')?\b',s)}
    months.update(int(x) for x in re.findall(r'\b(?:19|20)\d\d[-/](0?[1-9]|1[0-2])\b',s))
    return years,months

def focus(request):
    s=norm(request)
    if re.search(r'\b(?:update|replace|instead|changed|old preference)\b',s):
        s=re.split(r'\bnot\s+',s)[-1]
    return s

def calendar(w):
    return w.isdigit() or any(m[:6]==w or m[:3]==w for m in MONTHS)

class Mask:
    def __init__(self):
        self.hidden=defaultdict(dict)

    def forget(self,request,rows):
        # Ephemeral per-stream state. Discard entries whose source has been purged.
        active={r.id for r in rows}
        for k in list(self.hidden):
            if k not in active:
                del self.hidden[k]
        source=focus(request)
        query=words(source)
        years,months=dates(source)
        families=[v for k,v in GROUPS if k.intersection(terms(source))]
        broad=bool(re.search(r'\b(?:all|any|everything|anything|category|entire|information|details|stuff)\b',source))
        docs=[(r.id,s,words(s)) for r in rows for s in pieces(r.content)]
        freq=Counter(w for _,_,ws in docs for w in ws)
        rare={w for w in query if len(w)>=4 and not calendar(w) and freq[w]<=max(2,len(docs)*.02)}
        for key,s,ws in docs:
            common=len(ws & query)
            if common>=4 or (common>=2 and common>=.4*len(ws)):
                level=1
            else:
                y,m=dates(s)
                time_match=bool(years & y and (not months or m & months))
                topical=broad and any(f & ws for f in families)
                if time_match or topical:
                    level=2
                elif common>=2 or rare & ws or (broad and families and FIRST.search(s) and PERSONAL.search(s)):
                    level=3
                else:
                    continue
            self.hidden[key][s]=min(level,self.hidden[key].get(s,4))

    def apply(self,builder,packet,level):
        if not self.hidden or not packet.items:
            return packet
        items=[]
        for item in packet.items:
            blocked=self.hidden.get(item.memory_id,{})
            if not blocked:
                items.append(item)
                continue
            retained=[]
            for part in re.split(r'(?<=[.!?])\s+',item.content):
                s=norm(part)
                clipped=s.endswith('…')
                if not any(n<=level and (s==t or (clipped and t.startswith(s[:-1].rstrip())))
                           for t,n in blocked.items()):
                    retained.append(part)
            if retained:
                content=' '.join(retained)
                items.append(replace(item,content=content,estimated_tokens=builder.token_estimator.estimate(content)))
        header=packet.rendered.split('\n\n[',1)[0]
        rendered=builder._render(header,items)
        n=builder.token_estimator.estimate(rendered)
        assert n<=3000 and len(items)<=len(packet.items)
        return replace(packet,items=items,rendered=rendered,estimated_tokens=n)
