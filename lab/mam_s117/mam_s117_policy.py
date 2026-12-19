"""Conservative property-local decisions over the pinned S1.16 reader."""
import re
from scripts.mam_s116_policy import Router, guard, reader, RELATION, BLOCK

MEAL = re.compile(r"\b(?:comemos|coméis|comen|comeremos|almorzamos|cenamos)\b", re.I)
BREAK = re.compile(r"[.;!\n]|\b(?:but|pero)\b", re.I)
CONFIRMED = re.compile(
    r"(?:(?:el |la |the )?SUBJECT confirmad[oa] en EVENT|"
    r"(?:signed|verified|final) (?:order|document|contract|notice) confirms SUBJECT at EVENT)", re.I)
OPEN = re.compile(r"\b(?:disput\w*|duda|conflict\w*|quizá|maybe|uncertain|perhaps|pendiente)\b|[?¿]", re.I)


def scope(state):
    if len(state["history"]) < 2:
        return None
    wanted = guard.topics(state["detail"])
    if len(wanted) != 1:
        return None
    text = state["history"][-1]
    masked = guard.without_names(state, text)
    subjects = guard.topics(MEAL.sub("comida", masked))
    if MEAL.search(masked) and subjects.isdisjoint(wanted) and len(subjects)==1:
        return "hold", None, None
    if len(subjects)<2 or not subjects & wanted:
        return None
    pattern = guard.PATTERNS[next(iter(wanted))]
    refs = guard.literal(state)
    # Coordinated, unqualified positives can use the existing complete grammar
    # after resolving overlapping names. Each clause must own its candidate.
    from scripts.mam_s116_policy import direct
    proof = direct(state, refs)
    if proof:
        return "scoped", None, proof
    # Only independently anchored propositions. A shared hedge or trailing
    # qualification of unknown scope must go through the ordinary D route.
    bounds = [(0,0), *(m.span() for m in BREAK.finditer(masked)), (len(text),len(text))]
    local = []
    uncertain = False
    for (_,a),(b,_) in zip(bounds,bounds[1:]):
        if not text[a:b].strip():
            continue
        chunk = masked[a:b]
        topics = guard.topics(chunk)
        if not topics and re.fullmatch(r"\s*(?:hoja firmada|signed document|official notice|acta firmada)\s*",chunk,re.I):
            continue
        if len(topics)!=1:
            return None
        if topics!=wanted:
            uncertain |= bool(OPEN.search(chunk))
            continue
        candidates = [p for p in refs if a<=p["start"] and p["end"]<=b]
        if len(candidates)!=1 or BLOCK.search(chunk) or OPEN.search(chunk):
            return None
        p = candidates[0]
        if not guard.valid(state,p):
            return None
        relation = pattern.sub("SUBJECT",text[a:p["start"]]+"EVENT"+text[p["end"]:b]).strip()
        if not CONFIRMED.fullmatch(relation):
            if (not RELATION.fullmatch(relation) or state.get("pending")
                    or state["current"] not in (None,p["event"])):
                return None
        local.append(p)
    if len(local)==1 and uncertain:
        return "scoped", None, local[0]
    return None


class Scoped(Router):
    def __init__(self):
        super().__init__("D")

    def plan(self,state):
        plan = scope(state)
        if not plan:
            return super().plan(state)
        self.routes["direct" if plan[0]=="scoped" else "hold"] += 1
        self.routes["isolated"] += 1
        return plan

    def decide(self,state,plan,answer):
        if plan[0]!="scoped":
            return super().decide(state,plan,answer)
        _,_,proof = plan
        assert answer is None and proof in guard.literal(state) and guard.valid(state,proof)
        pending = state.setdefault("pending",[])
        action = "resolve" if pending or state["current"] not in (None,proof["event"]) else "accept"
        pending.clear()
        state.setdefault("journal",[]).append(dict(action=action, candidates=[], active=proof,
                                                   route="direct", scope="property"))
        return proof
