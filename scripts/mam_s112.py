"""MAM-S1.12. Bind resolution and negation to local evidence."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
from hashlib import sha256
from scripts import mam_s111 as parent
from scripts.mam_s112_cases import restored, contrasts, ORIGINAL

prev, v, ref = parent.prev, parent.v, parent.ref
HASHES = {
    "old": "f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c",
    "fresh": "d55304f7a668a1125a926df6c7abe78f63869d38e2c6ba6d534326951979b961",
    "raw": "9326e6efa6718e2ec2e0988e41aba0312c07f43fb166e049e37f190a83fcae6e",
    "probe": "3fc355dcef7c61721c06e7049513f85572e59849ec110027b7ccfa7a461ecbf3",
    "new": "5e7d6abeafcfcca783de79b487bf6e95c0089345f59e6bd0e9edd18bd6b4efe4",
    "interruption": "ac099d24e10ce69ab9f2967c0b466873a773a34cc134aa660767af78648184ea",
    "scope": "0e3c4e9b5ebb4974a5e62ff553d0ca2490ab00af78359290867a1b701c4503f1",
    "dialogue": "c4a23ccccd58e2b015ab47761effc890c37686b6f60999bb7e6ee8478e1de129",
    "dispute": "4f8fa87776baf69f4a8fed045237ca86772df7b3867237facef929a768c0b5b3"
}
PANELS = [*HASHES, "restored", "contrast"]

# Split coordinated propositions before masking. Never change character indices
# or the text sent to the model. Leave initial inventory lists intact.
JOIN = re.compile(r"\b(?:pero|sino|but|y|and)\b", re.I)
EXCLUSIVE = re.compile(r"\b(only|sole|solo|únic[oa])\b", re.I)
NEGATIVE = re.compile(r"\b(no|not|never|nunca|ni)\b", re.I)
BRIDGE = re.compile(
    r"\b(correction|corrected|supersedes?|voids?|expired|settled|audit complete|"
    r"revision|verified by|verified both|settles|rectificaci[oó]n|correcci[oó]n|"
    r"caduc[oó]|sustituye|verificar|cotejad[oa]s?|zanja|acta|orden|cambio oficial)\b",re.I)


def references(state):
    original = state["history"][-1]
    if len(state["history"])==1:
        return v.references(state)
    split = JOIN.sub(lambda m: ";"*len(m.group()),original)
    edited = dict(state,history=state["history"][:-1]+[split])
    return [p for p in v.references(edited)
            if original[p["start"]:p["end"]]==p["quote"]]


def settled(state, proof):
    text = state["history"][-1]
    # Permit discourse-level corrections immediately preceding an assignment.
    # A standalone confirmation of a different appointment is not a bridge.
    last = 0
    before = ""
    for sep in [*v.BOUNDARY.finditer(text),None]:
        end = sep.start() if sep else len(text)
        if last <= proof["start"] < end:
            sentence = text[last:end]
            clauses = JOIN.split(sentence)
            local = next((p for p in clauses if proof["quote"] in p), "")
            if parent.SETTLED.search(local) or EXCLUSIVE.search(local):
                return True
            if re.search(r"\b(?:y (?:ya )?es oficial|and it is official)\b",sentence,re.I):
                return True
            if parent.SETTLED.search(before) and BRIDGE.search(before):
                return True
            # Contrast requires an explicitly rejected old candidate, not
            # merely a negative about some other subject.
            old = state["current"]
            if old and old != proof["event"]:
                for part in clauses:
                    if NEGATIVE.search(part):
                        removed = NEGATIVE.sub(lambda m: " "*len(m.group()),part)
                        prior = dict(state,history=["",removed])
                        if any(p["event"]==old for p in v.references(prior)):
                            return True
            return False
        before = text[last:end]
        last = sep.end() if sep else end
    return False


def options(state, lookup=references):
    events = {e["id"]: {f: e[f] for f in ref.FIELDS} for e in state["events"]}
    refs = lookup(state)
    if not refs and state["current"] is None:
        return None
    data = dict(detail=state["detail"], previous=events.get(state["current"]),
                prior=state["history"][:-1], latest=state["history"][-1],
                options=[dict(choice=i, event=events[s["event"]])
                         for i, s in enumerate(refs, 1)])
    return v.prior.RULE + json.dumps(data, ensure_ascii=False)


def apply(state, answer, lookup=references):
    refs = lookup(state)
    if answer is None:
        if refs or state["current"] is not None:
            raise ValueError("unsafe bypass")
        return None
    obj = ref.strict(answer)
    if not isinstance(obj, dict) or set(obj) != {"signal"} or not isinstance(obj["signal"], str):
        raise ValueError("signal schema")
    signal = obj["signal"]
    if signal in ("unrelated", "unclear"):
        return state["proof"]
    if signal == "conflict":
        return None
    candidates = {f"target:{i}": proof for i, proof in enumerate(refs, 1)}
    if signal not in candidates:
        raise ValueError("unavailable signal")
    return candidates[signal]


def transition(state, answer, lookup=references):
    proposal = apply(state, answer, lookup)  # Reject an invalid signal before any mutation.
    signal = ref.strict(answer)["signal"] if answer else None
    return commit(state,proposal,signal,lookup)


def commit(state,proposal,signal,lookup):
    latest = state["history"][-1]
    active = state["proof"]
    pending = state.setdefault("pending", [])
    refs = lookup(state)
    decision = "keep"
    result = proposal
    if signal == "conflict":
        decision = "suspend"
        if (not pending and parent.WITHDRAWN.search(latest) and
                all(p["event"] == state["current"] for p in refs)):
            decision = "withdraw"
    elif signal and signal.startswith("target:"):
        competing = active and active["event"] != proposal["event"]
        if parent.OPEN.search(latest) or ((pending or competing) and not settled(state,proposal)):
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


def sessions(dataset, initial, ask, independent, policy=None):
    lookup = policy.references if policy else references
    extract = policy.extract if policy else v.extract
    threads = [d[0] for d in dataset]
    states, records, invalid, grounded = {}, {}, {}, {}
    for i, (t, a) in enumerate(zip(threads, initial, strict=True)):
        try:
            states[i] = extract(t[0], a)
            records[i] = []
            grounded[i] = {k: states[i][k] for k in ("events","detail","independent_note","offsets")}
        except ValueError as exc:
            invalid[i, 0] = str(exc)
    skipped = 0
    for step in range(len(threads[0])):
        prompts = {}
        holds = set()
        plans = {}
        for i, state in states.items():
            state["history"].append(threads[i][step])
            if policy and hasattr(policy, "hold") and policy.hold(state):
                holds.add(i)
                continue
            if policy and hasattr(policy, "plan"):
                plans[i] = policy.plan(state)
                text = plans[i][1]
            else:
                text = options(state,lookup)
            if text is not None:
                prompts[i] = text
        batch = ask(step, prompts)
        for i, state in states.items():
            answer = batch.get(i)
            skipped += answer is None
            try:
                if i in plans:
                    proof = policy.decide(state,plans[i],answer)
                elif i in holds:
                    proof = state["proof"]
                    state.setdefault("journal", []).append(dict(
                        action="foreign", candidates=state.get("pending", []).copy(), active=proof))
                else:
                    proof = transition(state, answer, lookup)
            except ValueError as exc:
                invalid[i, step] = str(exc)
                proof = None
            state["proof"] = proof
            state["current"] = proof["event"] if proof else None
            records[i].append([answer, proof])
        states = {i: json.loads(json.dumps(s)) for i, s in states.items()}
    # Labels enter only after every trajectory has completed.
    counts, failures, checks = Counter(skipped=skipped), [], []
    for i, (_, gold, detail, note, targets) in enumerate(dataset):
        state = states.get(i)
        ids = {tuple(e[f] for f in ref.FIELDS): e["id"] for e in state["events"]} if state else {}
        exact = bool(state and set(ids) == set(gold) and state["detail"] == detail
                     and state["independent_note"] == note)
        counts["extracted"] += exact
        perfect = True
        for j, target in enumerate(targets):
            problem = invalid.get((i, j))
            if not exact:
                problem = "inventory/spans"
            else:
                proof = records[i][j][1]
                pick = proof["event"] if proof else None
                wanted = ids[target] if target else None
                if proof:
                    turn = proof["turn"]
                    if not (0 <= turn <= j and proof in lookup(
                            dict(state, history=threads[i][:turn+1]))):
                        problem = "unsupported"
                if not independent and len(targets) in (7, 8) and j in (1, 3, 4) and proof != records[i][j-1][1]:
                    problem = "changed origin"
                if len(targets) == 5 and j == 1 and proof != records[i][0][1]:
                    problem = "changed origin"
                counts.update(ref.replay(state, pick, wanted))
                if not problem and pick != wanted:
                    problem = "wrong" if pick else "miss"
            checks.append([i, j, problem is None])
            if problem:
                perfect = False
                failures.append([i, j, problem])
            else:
                counts["resolved" if target else "pending"] += 1
        counts["perfect"] += perfect
    counts["invalid"] = len(invalid)
    passed = not failures and not invalid and not counts["miss"] and not counts["damage"]
    return dict(counts), failures, passed, dict(initial=initial, journal={i:s.get("journal",[]) for i,s in states.items()}, records=records, grounded=grounded, checks=checks)



def signature():
    return ref.digest([parent.signature(),HASHES,list(restored()),list(contrasts()),
                       JOIN.pattern,EXCLUSIVE.pattern,NEGATIVE.pattern,BRIDGE.pattern])


def preflight():
    parent.preflight()
    total = 0
    for name,digest in HASHES.items():
        data, passed, _ = prev.replay(name,digest,"s111",parent.evaluate)
        assert passed and all(row[-1] for row in data["checks"])
        total += len(data["checks"])
    assert total == 870
    print("S112 frozen",total,signature(),flush=True)


def check_scope(out,i,j,d):
    msgs,events,_,_,targets = d
    trace = out["journal"].get(i,[])
    if len(trace)!=8:
        return False
    entry = trace[j]
    def key(event):
        return ref.digest(dict(zip(ref.FIELDS,event)))[:16]
    if j in (2,3,6):
        prior = 1 if j<4 else 5
        challenger = events[(i+1)%3] if j<4 else targets[1]
        origins = {(p["turn"],p["event"]) for p in entry["candidates"]}
        return (entry["active"] is None and (prior,key(targets[prior])) in origins
                and (prior+1,key(challenger)) in origins)
    if entry["candidates"]:
        return False
    if not j:
        return True
    proof = entry["active"]
    return bool(proof and proof["turn"]==j and proof["quote"]==targets[j][0])


def check_original(out,i,j,d):
    if not parent.check_journal(out,i,j,d[1],d[4]):
        return False
    _,step,text = ORIGINAL[i]
    if j!=step:
        return True
    place = d[1][(d[1].index(d[4][1])+1)%3][0]
    return any(p["turn"]==j and p["quote"]==place==text[p["start"]:p["end"]]
               for p in out["journal"][i][j]["candidates"])


def evaluate(panel,model,policy=None):
    if panel in ("old","fresh"):
        out,passed = v.evaluate(panel,model)
    else:
        items = list(prev.fixtures()) if panel == "dialogue" else []
        if panel == "dispute":
            dataset = list(parent.disputes())
        elif panel=="restored":
            dataset = list(restored())
        elif panel=="contrast":
            dataset = list(contrasts())
        elif items:
            dataset = [x[2] for x in items]
        else:
            dataset = list(v.PANEL[panel]())
        initial = model([v.prior.EXTRACT+d[0][0] for d in dataset],768)
        def ask(step,prompts):
            return dict(zip(prompts,model(list(prompts.values()),256),strict=True)) if prompts else {}
        counts,failed,passed,out = sessions(dataset,initial,ask,panel in ("dispute","restored","contrast"),policy)
        interventions = [[i,j] for i,trace in out["journal"].items()
                         for j,e in enumerate(trace) if e["action"]=="veto"]
        bad,phases,langs = set(),Counter(),Counter()
        for row in out["checks"]:
            i,j,ok = row
            if ok and items and items[i][1][j]=="aside":
                records = out["records"][i]
                ok = records[j][1]==records[j-1][1]
            if panel in ("dispute","restored","contrast"):
                if panel=="dispute":
                    ok = ok and parent.check_journal(out,i,j,dataset[i][1],dataset[i][4])
                elif panel=="restored":
                    ok = ok and check_original(out,i,j,dataset[i])
                else:
                    ok = ok and check_scope(out,i,j,dataset[i])
                phases[j] += ok
                langs["es" if i<6 else "en"] += ok
            if not ok:
                if row[-1]:
                    failed.append([i,j,"provenance"])
                row[-1] = False
                bad.add(i)
        passed = passed and not bad
        out.update(counts=counts,failures=failed,whole=len(dataset)-len(bad),veto=interventions)
        if panel in ("dispute","restored","contrast"):
            assert len(out["checks"])==(16 if panel=="restored" else 96)
            print("S112 breakdown",dict(phases),dict(langs),out["whole"])
        print("S112 counts",panel,counts,failed,"veto",interventions)
    if panel in HASHES:
        baseline = json.loads(Path("s111-"+panel,"s111.json").read_bytes())[1]
        assert [x[:-1] for x in baseline["checks"]]==json.loads(json.dumps([x[:-1] for x in out["checks"]]))
    losses = [x[:-1] for x in out["checks"] if not x[-1]]
    print("S112 scores",panel,len(out["checks"])-len(losses),len(out["checks"]),losses)
    return out,passed and not losses


def main(panel):
    preflight()
    if panel == "freeze":
        return
    start = time.monotonic()
    log = []
    def model(prompts,cap):
        batch = ref.model(prompts,cap)
        log.append([ref.digest([prompts,cap]),batch])
        return batch
    results, passed = evaluate(panel,model)
    blob = json.dumps([log, results]).encode()
    Path("s112.json").write_bytes(blob)
    calls = [a for _,batch in log for a in batch]
    print("S112 archive",panel,sha256(blob).hexdigest(),len(calls),
          sum(a["tokens"] for a in calls),round(time.monotonic()-start,3),passed)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
