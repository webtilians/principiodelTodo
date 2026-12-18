"""Deterministic entity, topic and provenance checks for research readers."""
import re
from scripts import mam_s114_policies as prior

# Bilingual property vocabulary. Unknown text is not proof of a topic switch.
FAMILIES = (
    r"styl(?:ing|ist|ists)|makeup|maquillaje|estilismo|estilista",
    r"travel|expenses?|mileage|reimbursement|viaje|dietas|desplazamiento",
    r"wrap(?:ping|ped)?|envoltorio|envolver|empaquetado",
    r"deliver(?:y|ies|ed)?|courier|dropping off|reparto|entrega|envío",
    r"translation|interpreting|interpreter|traducción|traduc\w*|intérprete|idiomas?",
    r"record(?:ing|ings|ed)|film(?:ing|ed)|videos?|vídeos?|grab(?:ar|a|an|ación|ado)",
    r"insur\w*|polic(?:y|ies)|póliza|seguro",
    r"food|lunch|meals?|dinner|comida|almuerzo|comer\w*|cena",
    r"parking|aparcamiento|estacionamiento",
    r"accommodation|hotel|alojamiento",
    r"breakfast|desayuno",
    r"deposit|depósito|fianza",
    r"captions?|subtitles?|subtítulos?",
    r"transport|shuttles?|traslado|lanzadera|transporte",
    r"prices?|precio|coste|tarifa",
    r"payment|pago|invoice|factura",
)
PATTERNS = tuple(re.compile(r"\b(?:"+x+r")\b",re.I) for x in FAMILIES)
SPLIT = re.compile(r"[.!?;,\n]|\b(?:and|but|y|pero|sino)\b",re.I)


def topics(text):
    return {i for i,rx in enumerate(PATTERNS) if rx.search(text)}


def without_names(state,text):
    names = sorted({e["venue"] for e in state["events"]},key=len,reverse=True)
    pattern = r"(?<!\w)(?:"+"|".join(map(re.escape,names))+r")(?!\w)"
    return re.sub(pattern,lambda m:" "*len(m.group()),text)


def foreign(state,span=None):
    if len(state["history"])<2:
        return False
    wanted = topics(state["detail"])
    if not wanted:
        return False
    text = without_names(state,state["history"][-1])
    if span is not None:
        pos = span["start"]
        left,right = 0,len(text)
        for sep in SPLIT.finditer(text):
            if sep.end()<=pos:
                left = sep.end()
            elif sep.start()>=span["end"]:
                right = sep.start()
                break
        local = topics(text[left:right])
        if local:
            return not (local & wanted)
    subjects = topics(text)
    return bool(subjects and not subjects & wanted)


def literal(state):
    return prior.whole_names(state)


def anchored(history,p):
    return (0<=p["turn"]<len(history) and
            0<=p["start"]<p["end"]<=len(history[p["turn"]]) and
            history[p["turn"]][p["start"]:p["end"]]==p["quote"])


def valid(state,p):
    h = state["history"]
    if p["turn"]!=len(h)-1 or not anchored(h,p) or foreign(state,p):
        return False
    if "antecedent" not in p:
        return p in literal(state)
    source = p["antecedent"]
    if not anchored(h,source) or source["event"]!=p["event"] or source["turn"]>=p["turn"]:
        return False
    cue = p.get("cue")
    if cue is not None:
        if source["turn"]!=0 or cue["turn"]!=len(h)-2 or not anchored(h,cue):
            return False
        # The complete inventory mention must have no overlapping, competing
        # event assignment. Re-derive position from the original message.
        match = prior.ORDINAL.fullmatch(cue["quote"])
        if not match or prior.ordered_source(state,match)!=source:
            return False
    else:
        prefix = dict(state,history=h[:-1])
        if source["turn"]!=len(h)-2 or source not in literal(prefix) or foreign(prefix,source):
            return False
    # Rebuild with the canonical full-name lookup, including journal checks.
    return p in prior.anaphora(state,literal)


class Validator(prior.Policy):
    def hold(self,state):
        return foreign(state)

    def references(self,state):
        return [p for p in super().references(state) if valid(state,p)]


def factory(arm):
    return Validator(arm) if arm.startswith("V") else prior.Policy(arm)
