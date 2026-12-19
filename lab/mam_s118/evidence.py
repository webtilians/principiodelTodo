"""Literal venue contract. The independent verifier never calls the writer."""
import re
from collections import defaultdict
from scripts.mam_s117_policy import Scoped, guard, reader
from scripts.mam_s116_policy import direct


def inventory(state):
    names = defaultdict(set)
    for e in state["events"]:
        if e["venue"]:
            names[e["venue"]].add(e["id"])
    return names


def span(turn,a,b,name,event):
    return dict(turn=turn,start=a,end=b,quote=name,event=event)


def write_names(state):
    names = inventory(state)
    text = state["history"][-1]
    matches = []
    for name,ids in names.items():
        for m in re.finditer(r"(?=(?<!\w)"+re.escape(name)+r"(?!\w))",text):
            matches.append((m.start(),m.start()+len(name),name,ids))
    # A crossing overlap with no unique maximal owner stays unresolved.
    maximal = [(a,b,n,ids) for a,b,n,ids in matches if not any(
        c<=a and b<=d and (c,d)!=(a,b) for c,d,_,_ in matches)]
    return [span(len(state["history"])-1,a,b,n,next(iter(ids)))
            for a,b,n,ids in sorted(maximal) if len(ids)==1 and
            sum(c<b and a<d for c,d,_,_ in maximal)==1]


def verify_names(state):
    text = state["history"][-1]
    found = []
    for e in state["events"]:
        name = e["venue"]
        if not name:
            continue
        pos = text.find(name)
        while pos>=0:
            end = pos+len(name)
            left,right = text[max(0,pos-1):pos],text[end:end+1]
            if not any(c.isalnum() or c=="_" for c in (left,right)):
                found.append((pos,end,e["id"]))
            pos = text.find(name,pos+1)
    # Delete strict subspans, then count owners of every source character.
    owners = defaultdict(set)
    for start,end,event in found:
        if any(i<=start and j>=end and j-i>end-start for i,j,_ in found):
            continue
        for offset in range(start,end):
            owners[offset].add((start,end,event))
    return [span(len(state["history"])-1,a,b,text[a:b],eid)
            for a,b,eid in sorted(set(found))
            if all(owners[k]=={(a,b,eid)} for k in range(a,b))]


def merge(state,refs,names):
    venues = inventory(state)
    return [p for p in refs if p["quote"] not in venues or "antecedent" in p] + names


def verify(state):
    return merge(state,reader.references(state),verify_names(state))


class Canonical(Scoped):
    def plan(self,state):
        if len(state["history"])>1 and not guard.foreign(state):
            literals = guard.literal(state)
            refs = merge(state,literals,write_names(state))
            proof = direct(state,refs)
            if proof and proof in literals and guard.valid(state,proof):
                self.routes["direct"] += 1
                self.routes["canonical"] += 1
                return "scoped",None,proof
        return super().plan(state)

    def decide(self,state,plan,answer):
        # Validate before allowing mutations of the pending list or journal.
        from copy import deepcopy
        draft = deepcopy(state)
        p = super().decide(draft,plan,answer)
        if (p and p["turn"]==len(state["history"])-1 and "antecedent" not in p
                and p["quote"] in inventory(state) and p not in write_names(state)):
            self.routes["rejected"] += 1
            state.setdefault("journal",[]).append(dict(action="blocked",
                candidates=state.get("pending",[]).copy(),active=state["proof"]))
            return state["proof"]
        state.update(draft)
        return p
