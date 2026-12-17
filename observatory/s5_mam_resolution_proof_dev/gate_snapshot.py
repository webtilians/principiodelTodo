# Exact selected statements: #381 at 3246a084c25e1fb526e8744b3915eb1b922bef7d.

SETTLED = re.compile(
    r"\b(correction|corrected|supersedes?|voids?|expired|confirmed|verified|"
    r"final|only valid|signed|settled|audit complete|alone|binding amendment|"
    r"rectificaci[oó]n|correcci[oó]n|definitiv[ao]|firmad[ao]|vigente|"
    r"caduc[oó]|sustituye|verificad[oa]|verificar|confirmad[ao]|"
    r"oficial|zanja|valida|cotejad[oa]s?|revisad[ao]s?)\b", re.I)

OPEN = re.compile(
    r"\b(conflicting|incompatible|unresolved|disagree|still disputed|"
    r"cannot tell|not (?:yet )?(?:confirmed|verified|settled|final)|"
    r"sin resolver|en disputa|contradictori[ao]s?|discrepan|"
    r"no (?:sé|está confirmado|está resuelto)|sigo sin)\b", re.I)

WITHDRAWN = re.compile(
    r"\b(cancelled|canceled|called off|scrapped|withdrawn|revoked|"
    r"cancelad[ao]|anul[aoó]|suspende|anulad[ao])\b", re.I)

def transition(state, answer):
    proposal = v.apply(state, answer)  # Reject an invalid signal before any mutation.
    signal = ref.strict(answer)["signal"] if answer else None
    latest = state["history"][-1]
    active = state["proof"]
    pending = state.setdefault("pending", [])
    refs = v.references(state)
    decision = "keep"
    result = proposal
    if signal == "conflict":
        decision = "suspend"
        if (not pending and WITHDRAWN.search(latest) and
                all(p["event"] == state["current"] for p in refs)):
            decision = "withdraw"
    elif signal and signal.startswith("target:"):
        competing = active and active["event"] != proposal["event"]
        if OPEN.search(latest) or ((pending or competing) and not SETTLED.search(latest)):
            decision = "veto"
            result = None
        else:
            decision = "resolve" if pending or competing else "accept"
            pending.clear()
    if decision in ("suspend","veto"):
        # In a conflict Luna emits no ID. Retain literal alternatives as
        # candidates only, never as confirmed facts. Preserve each origin.
        for proof in [active, *refs]:
            if proof and proof not in pending:
                pending.append(proof)
    entry = dict(action=decision, candidates=pending.copy(), active=result)
    state.setdefault("journal", []).append(entry)
    return result
