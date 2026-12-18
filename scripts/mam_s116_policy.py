"""Same evidence, different timing. Direct binding requires a positive grammar."""
import re
from collections import Counter
from scripts import mam_s112 as reader
from scripts import mam_s115_policy as guard

BLOCK = re.compile(
    r"[?¿]|\b(no|not|never|ni|sin|if|si|would|maybe|perhaps|could|might|"
    r"quizá|puede|duda|posible|guess|dispute|instead|another|other|or|o|"
    r"either|contradice|versión|según|creo|unless|except|salvo)\b",re.I)
RELATION = re.compile(
    r"(?:(?:el |la |the )?SUBJECT (?:is |es )?(?:at|for|en|para) (?:las )?EVENT|"
    r"EVENT (?:for|para) (?:el |la |the )?SUBJECT)",re.I)


def direct(state,refs):
    text = state["history"][-1]
    if (len(state["history"])<2 or state.get("pending") or BLOCK.search(text)
            or reader.parent.OPEN.search(text) or reader.parent.WITHDRAWN.search(text)):
        return None
    wanted = guard.topics(state["detail"])
    if len(wanted)!=1:
        return None
    pattern = guard.PATTERNS[next(iter(wanted))]
    masked = guard.without_names(state,text)
    if re.sub(r"(?:SUBJECT )+SUBJECT","SUBJECT",pattern.sub("SUBJECT",masked)).count("SUBJECT")!=1:
        return None
    # Each coordinated clause must have its own property and candidate.
    # "Parking at Elm and Oak" is not a unique relation.
    bounds = [(-1,0)]+[m.span() for m in guard.SPLIT.finditer(masked)]+[(len(text),len(text))]
    for (_,left),(right,_) in zip(bounds,bounds[1:]):
        if not text[left:right].strip():
            continue
        if len(guard.topics(masked[left:right]))!=1:
            return None
        if sum(left<=p["start"] and p["end"]<=right for p in refs)!=1:
            return None
    matches = []
    for p in refs:
        if not guard.valid(state,p) or state["current"] not in (None,p["event"]):
            continue
        a,b = p["start"],p["end"]
        # Mask only the selected evidence. Other venue tokens must not vanish
        # inside an accepted clause. Reject overlapping and vague positives.
        prefix = guard.SPLIT.split(text[:a])[-1]
        suffix = guard.SPLIT.split(text[b:])[0]
        clause = pattern.sub("SUBJECT",prefix+"EVENT"+suffix).strip()
        if RELATION.fullmatch(clause.replace("SUBJECT SUBJECT","SUBJECT")):
            matches.append(p)
    return matches[0] if len(matches)==1 else None


class Router:
    extract = staticmethod(reader.v.extract)
    references = staticmethod(reader.references)

    def __init__(self,arm):
        self.arm = arm
        self.validator = guard.Validator("V")
        self.routes = Counter()

    def plan(self,state):
        refs = reader.references(state)
        if self.arm in ("A","D") and guard.foreign(state):
            mode,prompt,p = "hold",None,None
        else:
            p = direct(state,refs) if self.arm in ("C","D") else None
            if p:
                mode,prompt = "direct",None
            else:
                mixed = (len(refs)>1 or state.get("pending") or
                         len(guard.topics(guard.without_names(state,state["history"][-1])))>1)
                pre = self.arm=="A" or (self.arm=="D" and not mixed)
                mode = "pre" if pre else "post"
                prompt = reader.options(state,self.validator.references if pre else reader.references)
        self.routes[mode if prompt or mode in ("direct","hold") else "bypass"] += 1
        return mode,prompt,p

    def decide(self,state,plan,answer):
        mode,_,p = plan
        lookup = self.validator.references
        if mode=="direct":
            assert answer is None and p in lookup(state)
            result = reader.commit(state,p,"target:direct",lookup)
            assert result==p
            state["journal"][-1]["route"]="direct"
            return result
        if mode=="pre":
            return reader.transition(state,answer,lookup)
        if mode=="post":
            proposal = reader.apply(state,answer)
            signal = reader.ref.strict(answer)["signal"] if answer else None
            rejected = signal and signal.startswith("target:") and proposal not in lookup(state)
            if not guard.foreign(state) and not rejected:
                return reader.commit(state,proposal,signal,lookup)
            self.routes["blocked"] += 1
        # Retain only the prior proof; a rejected candidate never enters the journal.
        state.setdefault("journal",[]).append(dict(action="foreign" if mode=="hold" else "blocked",
            candidates=state.get("pending",[]).copy(),active=state["proof"]))
        return state["proof"]
