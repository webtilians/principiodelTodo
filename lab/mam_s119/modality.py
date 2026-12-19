"""Classify speech acts separately from selecting an event."""
import re
from scripts.evidence import Canonical, guard, write_names


def words(pattern):
    return re.compile(r"\b(?:"+pattern+r")\b",re.I)


HYP = words(r"quizá[s]?|tal vez|si|sup[oó]n|imagina|posibilidad|hipótesis|podría\w*|"
            r"sería|fuera|fuese|a lo mejor|puede que|idea|suposición|maybe|perhaps|"
            r"what if|if|suppose|imagine|might|could|would|hypothetical|guess|possibly")
INTENT = words(r"voy a|pienso|quiero|mi intención|tengo (?:la )?intención|planeo|"
               r"pediré|solicitaré|intentaré|me propongo|tengo pensado|"
               r"i(?:'ll| will| intend| plan| want| aim|'m going| am going| mean)|my plan|planning to")
DISPUTE = words(r"contradic\w*|incompatibles?|discrep\w*|no coinciden|se contradicen|"
                r"versiones (?:distintas|opuestas)|en disputa|chocan|conflict\w*|"
                r"disagree\w*|contradict\w*|incompatible|clash\w*|inconsistent|do not match")
FINAL = words(r"corrección|rectificación|cambio oficial|confirmad[oa]|confirma|"
              r"definitiv[oa]|sustituye|vigente|ya es oficial|queda fijad[oa]|"
              r"correction|corrected|confirmed|confirms|replaces|supersedes|final|officially|"
              r"now effective|signed amendment")
NEG = words(r"no|ni|sin|nunca|not|never|neither|unconfirmed|pending|pendiente|unless|except")
REVISION = words(r"cancel\w*|retir\w*|anul\w*|withdraw\w*|revok\w*|descart\w*|instead of|en vez de")
REQUEST = words(r"pedir\w*|solicitar\w*|proponer|intentar\w*|ask|request|propose|try|apply")


def classify(text):
    text = text.replace("’","'")
    hypothetical = HYP.search(text)
    intent = INTENT.search(text)
    disputed = DISPUTE.search(text)
    # A negated confirmation is not a new completed change.
    effective = FINAL.search(re.sub(
        r"\b(?:not (?:yet )?|sin |no (?:está |se ha )?)(?:confirm\w*|final)\b","",text,flags=re.I))
    if disputed:
        if effective or hypothetical or (intent and REQUEST.search(text)):
            return "?"
        return "X"
    if hypothetical or intent:
        if effective or REVISION.search(text):
            return "?"
        if hypothetical and (not intent or hypothetical.start()<intent.start()):
            return "H"
        return "I"
    if effective and not NEG.search(text) and not re.search(r"[?¿]",text):
        return "R"
    return "?"


class Modal(Canonical):
    def plan(self,state):
        if len(state["history"])<2:
            return super().plan(state)
        text = guard.without_names(state,state["history"][-1])
        act = classify(text)
        topics = guard.topics(text)
        wanted = guard.topics(state["detail"])
        self.routes["label_"+act] += 1
        if len(wanted)!=1 or topics!=wanted:
            return super().plan(state)
        proofs = [p for p in write_names(state) if guard.valid(state,p)]
        if act in ("H","I") and not REVISION.search(text):
            self.routes["retain_"+act] += 1
            return "retain",None,None
        if act=="X" and state["proof"] and any(p["event"]!=state["current"] for p in proofs):
            self.routes["dispute"] += 1
            return "dispute",None,proofs
        if (act=="R" and len(proofs)==1 and len(write_names(state))==1
                and not REVISION.search(text) and not REQUEST.search(text)
                and not re.search(r"\b(?:or|o|either|another|otro|otra)\b",text,re.I)
                and all(p["event"]==proofs[0]["event"] for p in guard.literal(state))):
            self.routes["direct"] += 1
            self.routes["revision"] += 1
            return "scoped",None,proofs[0]
        return super().plan(state)

    def decide(self,state,plan,answer):
        mode,_,refs = plan
        if mode not in ("retain","dispute"):
            return super().decide(state,plan,answer)
        assert answer is None
        pending = state.setdefault("pending",[])
        proof = state["proof"]
        if mode=="dispute":
            for p in [proof,*refs]:
                if p and p not in pending:
                    pending.append(p)
            proof = None
        state.setdefault("journal",[]).append(dict(action=mode,candidates=pending.copy(),active=proof))
        return proof
