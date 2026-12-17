"""Independent, source-bound reader policies. No corpus or labels."""
import json
import re
from scripts import mam_s112 as base


def whole_names(state):
    """Match whole inventory names longest first, preserving original offsets."""
    text = state["history"][-1]
    names = sorted({e["venue"] for e in state["events"]},key=lambda n:(-len(n),n))
    if not names or not all(names):
        return base.references(state)
    # Temporary equal-width aliases never enter the prompt or stored evidence.
    occupied = set("".join(state["history"])) | set("".join(names))
    free = (chr(n) for n in range(0xe000,0xf900) if chr(n) not in occupied)
    aliases = {name:next(free)*len(name) for name in names}
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape,names)) + r")(?!\w)"
    masked = re.sub(pattern,lambda m:aliases[m.group()],text)
    if masked==text:
        return base.references(state)
    events = [dict(e,venue=aliases[e["venue"]]) for e in state["events"]]
    shadow = dict(state,events=events,history=state["history"][:-1]+[masked])
    return [dict(p,quote=text[p["start"]:p["end"]]) for p in base.references(shadow)]


ORDINAL = re.compile(r"\b(first|second|third|middle|last|primer[ao]|segund[ao]|tercer[ao]|últim[ao])\b",re.I)
POINTER = re.compile(r"\b(esa|ese|allí|ahí|that one|that[’']s|there|they['’]ve)\b",re.I)
DENY = re.compile(r"\b(no|not|never|neither|sin|ni|nunca|quizá|maybe|either|or|o)\b",re.I)


def ordered_source(state,cue):
    """Require a single explicit position in a verifiable mention order."""
    intro = state["history"][0]
    matches = []
    for e in state["events"]:
        parts = [re.escape(e[f]) for f in base.ref.FIELDS]
        pattern = r"(?<!\w)" + r"[^.!?;\d]{1,20}".join(parts) + r"(?!\w)"
        hits = list(re.finditer(pattern,intro))
        if len(hits)!=1:
            return None
        m = hits[0]
        matches.append((m.start(),m.end(),e["id"]))
    matches.sort()
    if any(a[1]>b[0] for a,b in zip(matches,matches[1:])):
        return None
    word = cue.group().lower()
    if word=="middle" and len(matches)%2==0:
        return None
    index = (0 if word.startswith(("first","primer")) else
             1 if word.startswith(("second","segund")) else
             2 if word.startswith(("third","tercer")) else
             len(matches)//2 if word=="middle" else len(matches)-1)
    if index>=len(matches):
        return None
    left,right,key = matches[index]
    return dict(turn=0,start=left,end=right,quote=intro[left:right],event=key)


def anaphora(state,lookup):
    literal = lookup(state)
    history = state["history"]
    turn = len(history)-1
    if literal or turn<2:
        return literal
    latest,previous = history[-1],history[-2]
    pointer = POINTER.search(latest)
    if not pointer or DENY.search(latest) or "?" in latest:
        return []
    cue_text = re.split(r"[,;]\s*(?:no|not)\b",previous,flags=re.I)[0]
    if DENY.search(cue_text) or "?" in previous:
        return []
    cues = list(ORDINAL.finditer(cue_text))
    if len(cues)==1 and re.search(r"\b(mentioned|list|nombré|dije|dicho|lista)\b",cue_text,re.I):
        cue = cues[0]
        origin = ordered_source(state,cue)
        if not origin:
            return []
        link = dict(turn=turn-1,start=cue.start(),end=cue.end(),quote=cue.group())
    elif not cues:
        # Only an unambiguous, grounded assignment in the preceding turn.
        journal = state.get("journal",[])
        if len(journal)<turn:
            return []
        origin = journal[turn-1]["active"]
        refs = lookup(dict(state,history=history[:-1]))
        if not origin or len(refs)!=1 or origin!=refs[0]:
            return []
        link = None
    else:
        return []
    return [dict(turn=turn,start=pointer.start(),end=pointer.end(),quote=pointer.group(),
                 event=origin["event"],antecedent=origin,cue=link)]


def recover(text,answer):
    try:
        return base.v.extract(text,answer)
    except ValueError as failure:
        obj = base.ref.strict(answer)
        if not isinstance(obj,dict) or not isinstance(obj.get("detail",""),str):
            raise failure
        # A single standalone, indefinite assertion outside calendar triples.
        # Preserve every other field and rerun full validation.
        candidates = []
        for start,end,status in base.v.clauses(text):
            phrase = text[start:end]
            if (status=="candidate" and re.match(r"^(?:One|Un|Una)\s+\w+\s+\w+",phrase)
                    and not re.search(r"\d|[,;]|\b(?:and|or|y|o)\b",phrase,re.I)
                    and text[end:end+1]!="?" and phrase!=obj.get("preference")):
                candidates.append(phrase)
        if len(candidates)!=1:
            raise failure
        fixed = dict(answer,text=json.dumps(dict(obj,detail=candidates[0])))
        return base.v.extract(text,fixed)


class Policy:
    def __init__(self,arms):
        self.arms = arms
        self.extract = recover if "C" in arms else base.v.extract

    def references(self,state):
        lookup = whole_names if "A" in self.arms else base.references
        return anaphora(state,lookup) if "B" in self.arms else lookup(state)
