"""R9 experimental links. Only accepted requests and active row text enter this module."""
from collections import defaultdict
import re
from b100_r8_scope import (Ledger as Base, ARMS as EARLIER, BROAD, PERIOD, GROUPS,
    ranges, units, dates, periods, in_scope, focus, norm, words, terms, MONTHS)

ARMS=EARLIER+'OPQRS'
OWNER=re.compile(r"\b(?:i|we|my|our)\b")
OTHER=re.compile(r"\b(?:he|she|they|his|her|their|you|your|my (?:friend|brother|sister|mother|father|partner|manager|colleague|wife|husband|son|daughter))\b")
DENY=re.compile(r"\b(?:if|unless|maybe|perhaps|possibly|could|would|might|hypothetical|imagine|never|not|no|didn't|don't|wasn't|isn't|won't|can't|didn’t|don’t|wasn’t|isn’t|won’t|can’t|planned|planning|hope|wish)\b|\?")
PRIVATE=re.compile(r"\b(?:personal(?:ly)?|private|leisure|hobby|recreation|home use|outside (?:of )?(?:my )?work|for fun|off duty)\b")
WORK=re.compile(r"\b(?:at work|for work|in (?:my|our) (?:work|job|role|profession|career)|on the job|professionally|for (?:my|our) (?:work|job|clients?|employer)|for clients?|workplace|office|professional duties)\b")
BACK=re.compile(r"^(?:(?:and|which|that)\s+)?(?:this|that|it|these|those|which|all of (?:which|these)|that (?:event|trip|project)|the latter)\b")
ATTACH=re.compile(r"^(?:(?:and|which)\s+)?(?:since|from|in|during|on|starting|ending|as of|back in|until)\s+")
ACTOR_CHANGE=re.compile(r"^(?:and|but|or|yet|while|whereas|then|so)\s+(?:i|we|my|our)\b")
NOISE=set(terms('have had has were was been since from during after before this that then with use using also these those only about into some through other still regularly usually very time '+ ' '.join(MONTHS)))
CAREER=GROUPS[3][1]

def signature(s):
    return tuple(t for t in terms(s) if t not in NOISE and t not in CAREER and not t.isdigit())

def tri(tokens):
    return set(zip(tokens,tokens[1:],tokens[2:]))

def compatible(x,y):
    if min(len(set(x)),len(set(y)))<3:
        return False
    shared=len(set(x)&set(y))
    return bool(tri(x)&tri(y)) or (len(x)<=8 and shared>=3 and shared>=.8*len(set(x)))

def clean(s):
    return norm(s).strip(' ,.!')

def safe(s):
    return not (DENY.search(s) or OTHER.search(s) or PRIVATE.search(s))

def conflict(text,q):
    y,_=dates(text)
    qy,_=dates(q)
    return bool(y-qy or (periods(q) and periods(text)-periods(q)))

def list_tail(s):
    return bool(re.match(r'^(?:and|or)\s+',s) and not OWNER.search(WORK.sub('',s))
                and not re.search(r'\b(?:is|are|went|did|was|were|will|then|also|\w+ed)\b',s))

def linked(kind,left,right,q):
    if not safe(left+' '+right) or not OWNER.search(left):
        return False
    if ACTOR_CHANGE.search(right):
        return False
    if kind=='date':
        if conflict(left+' '+right,q):
            return False
        return bool(in_scope(right,q) and (BACK.search(right) or
                    (ATTACH.search(right) and not OWNER.search(right)
                     and not re.search(r'\b(?:began|started|changed|switched|moved|went)\b',right))))
    return bool(WORK.search(right) and (BACK.search(right) or
                (list_tail(right) and ',' in left) or
                re.match(r'^(?:for work|at work|professionally|in my (?:work|role|job))\b',right)))

class Ledger(Base):
    def __init__(self):
        super().__init__()
        self.edges=[]

    def forget(self,request,rows):
        super().forget(request,rows)
        number=self.ordinal
        self.edges=[e for e in self.edges if e[0] in self.originals and
                    (e[-1] is None or e[-1] in self.originals)]
        # Carry forward all L decisions without changing earlier arms.
        for table in self.index.values():
            for cuts in table.values():
                for j,(a,b,n,arms) in enumerate(cuts):
                    if n==number and 'L' in arms:
                        cuts[j]=(a,b,n,arms+'OPQRS')
        q=focus(request)
        y,m=dates(q)
        if y and (PERIOD.search(q) or (m and BROAD.search(q))):
            kind='date'
        elif BROAD.search(q) and GROUPS[3][0].intersection(terms(q)):
            kind='role'
        else:
            return

        support=defaultdict(list)
        pairs=[]
        for key,s in units(rows):
            spans=list(ranges(s))
            parts=[clean(s[a:b]) for a,b in spans]
            def scoped(t):
                return in_scope(t,q) if kind=='date' else bool(CAREER & words(t))
            for j,(a,b) in enumerate(spans):
                curr=parts[j]
                if not scoped(curr):
                    continue
                if OWNER.search(curr) and safe(curr) and (
                        (kind=='date' and not conflict(curr,q)) or
                        (kind=='role' and WORK.search(curr))):
                    sig=signature(curr)
                    for w in set(sig):
                        support[w].append((key,sig))
                for k in (j-1,j+1):
                    if k<0 or k>=len(parts):
                        continue
                    lo,hi=spans[k]
                    if ';' in s[min(b,hi):max(a,lo)]:
                        continue
                    left=parts[k]
                    if (kind=='role' and k==j-1 and k>0 and list_tail(left)
                        and ',' in parts[k-1] and OWNER.search(parts[k-1])
                        and ';' not in s[spans[k-1][1]:lo]):
                        lo=spans[k-1][0]
                        left=clean(s[lo:hi])
                    direct=k<j and linked(kind,left,curr,q)
                    if direct:
                        sig=signature(left)
                        for w in set(sig):
                            support[w].append((key,sig))
                        if kind=='role' and list_tail(curr):
                            full=signature(left+' '+curr)
                            for w in set(full):
                                support[w].append((key,full))
                    pairs.append((key,s,lo,hi,a,b,left,curr,direct))

        for key,s,lo,hi,a,b,claim,qual,direct in pairs:
            existing=self.index.get(key,{}).get(s,[])
            if any(start==lo and end==hi and 'L' in arms for start,end,_,arms in existing):
                continue
            witness=None
            if (not direct and OWNER.search(claim) and safe(claim+' '+qual)
                and not ACTOR_CHANGE.search(qual if lo<a else claim)
                and not re.search(r'\b(?:i|we)\s+(?:started|began|moved|switched|changed|went|took)\b',qual)
                and not (kind=='date' and conflict(claim+' '+qual,q))):
                sig=signature(claim)
                possible={t for w in set(sig) for t in support[w] if t[0]!=key and compatible(sig,t[1])}
                if possible:
                    witness=sorted(possible)[0][0]
            mode='attached' if direct else 'corroborated' if witness is not None else 'neighbor'
            arms='S'
            if direct or witness is not None:
                arms+=('O' if kind=='date' else 'P')+'Q'+('R' if direct else '')
            self.index.setdefault(key,{}).setdefault(s,[]).append((lo,hi,number,arms))
            self.edges.append((key,s,lo,hi,a,b,number,kind,mode,witness))
            self.audit['edge_'+kind+'_'+mode]+=1
