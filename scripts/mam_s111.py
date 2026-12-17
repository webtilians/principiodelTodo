"""MAM-S1.11. Deterministic arbitration over S1.9 grounded signals."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
from hashlib import sha256
from scripts import mam_s110 as prev
from scripts.mam_s111_cases import disputes

v = prev.v
ref = v.ref
HASHES = {
    "old": "f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c",
    "fresh": "224a4c157169c7aeae615fd1e0f79d9dc6837c78e84b740e2ed306c821274643",
    "raw": "1007f779e10383a7e37bab5a927fc99962752b939c15eb1f955067c6a66ea42d",
    "probe": "e1e02246d2343952eeef7f020379a64db2e64a1098ed97336fb072d3b7135f7a",
    "new": "53f4c7e77c35a424d5cc2d972eb5191600184f5662525adcd77d8c708335c842",
    "interruption": "9a4106266618f5e4bf1dcc584a37928ef0b9d7da886e4cb440bd4561727804ca",
    "scope": "74ef6db3a5f486f903d8938893e4a19460ed23492a6b9227540fab08a026292f",
    "dialogue": "8fe879f4bca0f3bcdc42c670d5d760b8f5732cb37c87e006c74c9080f042f3a5"
}
PANELS = [*HASHES, "dispute"]

# Evidence of supersession is required even if a model proposes a valid ID.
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


def sessions(dataset, initial, ask, independent):
    threads = [d[0] for d in dataset]
    states, records, invalid, grounded = {}, {}, {}, {}
    for i, (t, a) in enumerate(zip(threads, initial, strict=True)):
        try:
            states[i] = v.extract(t[0], a)
            records[i] = []
            grounded[i] = {k: states[i][k] for k in ("events","detail","independent_note","offsets")}
        except ValueError as exc:
            invalid[i, 0] = str(exc)
    skipped = 0
    for step in range(len(threads[0])):
        prompts = {}
        for i, state in states.items():
            state["history"].append(threads[i][step])
            text = v.options(state)
            if text is not None:
                prompts[i] = text
        batch = ask(step, prompts)
        for i, state in states.items():
            answer = batch.get(i)
            skipped += answer is None
            try:
                proof = transition(state, answer)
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
                    if not (0 <= turn <= j and proof in v.references(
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
    return ref.digest([prev.signature(), HASHES, list(disputes()), SETTLED.pattern,
                       OPEN.pattern, WITHDRAWN.pattern])


def inject(data):
    messages = list(prev.fixtures())[9][2][0]
    state = v.extract(messages[0],data["initial"][9])
    for step in range(3):
        state["history"].append(messages[step])
        answer,old = data["records"]["9"][step]
        assert v.apply(state,answer) == old
        proof = transition(state,answer)
        if step < 2:
            assert proof == old
        else:
            assert old and not proof and state["journal"][-1]["action"] == "veto"
            assert {p["turn"] for p in state["pending"]} == {1,2}
            print("S111 injected",old["quote"],"veto")
        state.update(proof=proof,current=proof["event"] if proof else None)


def preflight():
    prev.preflight()
    failures, total = [], 0
    for name,digest in HASHES.items():
        data, passed, _ = prev.replay(name,digest,"s110",prev.evaluate)
        assert passed == (name != "dialogue")
        total += len(data["checks"])
        failures += [(name,*row[:-1]) for row in data["checks"] if not row[-1]]
        if name == "dialogue":
            inject(data)
    assert total == 774 and failures == [("dialogue",9,2)]
    print("S111 frozen",total,failures,signature(),flush=True)


def check_journal(run,i,j,events,targets):
    trace = run["journal"].get(i,[])
    if len(trace) != 8:
        return False
    entry = trace[j]
    if j in (3,7) and entry["active"] != trace[j-1]["active"]:
        return False
    if 2 <= j <= 4:
        first = targets[1]
        other = events[(events.index(first)+1)%3]
        origins = {(p["turn"],p["event"]) for p in entry["candidates"]}
        for turn,expected in [(1,first),(2,other)]:
            key = ref.digest(dict(zip(ref.FIELDS,expected)))[:16]
            if (turn,key) not in origins:
                return False
        return entry["active"] is None
    return not entry["candidates"]


def evaluate(panel,model):
    if panel in ("old","fresh"):
        out,passed = v.evaluate(panel,model)
    else:
        items = list(prev.fixtures()) if panel == "dialogue" else []
        if panel == "dispute":
            dataset = list(disputes())
        elif items:
            dataset = [x[2] for x in items]
        else:
            dataset = list(v.PANEL[panel]())
        initial = model([v.prior.EXTRACT+d[0][0] for d in dataset],768)
        def ask(step,prompts):
            return dict(zip(prompts,model(list(prompts.values()),256),strict=True)) if prompts else {}
        counts,failed,passed,out = sessions(dataset,initial,ask,panel=="dispute")
        interventions = [[i,j] for i,trace in out["journal"].items()
                         for j,e in enumerate(trace) if e["action"]=="veto"]
        bad,phases,langs = set(),Counter(),Counter()
        for row in out["checks"]:
            i,j,ok = row
            if ok and items and items[i][1][j]=="aside":
                records = out["records"][i]
                ok = records[j][1]==records[j-1][1]
            if panel=="dispute":
                ok = ok and check_journal(out,i,j,dataset[i][1],dataset[i][4])
                phases[j] += ok
                langs["es" if i<6 else "en"] += ok
            if not ok:
                if row[-1]:
                    failed.append([i,j,"provenance"])
                row[-1] = False
                bad.add(i)
        passed = passed and not bad
        out.update(counts=counts,failures=failed,whole=len(dataset)-len(bad),veto=interventions)
        if panel=="dispute":
            assert len(out["checks"])==96
            print("S111 breakdown",dict(phases),dict(langs),out["whole"])
        print("S111 counts",panel,counts,failed,"veto",interventions)
    if panel in HASHES:
        baseline = json.loads(Path("s110-"+panel,"s110.json").read_bytes())[1]
        assert [x[:-1] for x in baseline["checks"]]==json.loads(json.dumps([x[:-1] for x in out["checks"]]))
    losses = [x[:-1] for x in out["checks"] if not x[-1]]
    print("S111 scores",panel,len(out["checks"])-len(losses),len(out["checks"]),losses)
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
    Path("s111.json").write_bytes(blob)
    calls = [a for _,batch in log for a in batch]
    print("S111 archive",panel,sha256(blob).hexdigest(),len(calls),
          sum(a["tokens"] for a in calls),round(time.monotonic()-start,3),passed)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
