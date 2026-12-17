"""S1.9 synthetic research. Source boundaries and coupled fixed/live trajectories."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import re
import sys
import time

from scripts import mam_s18 as prior
from scripts.mam_s19_cases import scope_cases

ref = prior.ref
PANEL = dict(prior.PANEL, scope=scope_cases)
HASHES = {
    "old": "c831960c22e0ffd3f5be094a33d4ff683ba112f8763df1794c05805f4d8dc21e",
    "fresh": "2b55e21a562858416c0283b23fa03a24e65cb77ae5e95cb04d483c590973829f",
    "raw": "5f480879a344225564b6005a0d22e917f6aa40d2875ce48ab64f7e661d4804d1",
    "probe": "6938704b009f6f5393fae9f19c96a169c196bacf2385990d21c611a781f9d3dc",
    "new": "eb8989e5d2d6cb236585125f4ad657317a7d21872b23aba5c976d5b12f3c3b80",
    "interruption": "77f66fb3051228d7d843cf382c009006f9173082ddea4f44d4576aca5b673e4c"
}

BOUNDARY = re.compile(r"[.!?;\n]+|,\s+(?:and|but|y|pero)\s+", re.I)
STATUS = [
    ("cancelled", r"\b(cancelled|canceled|cancelad[ao]|ruled out|descartad[ao])\b"),
    ("negated", r"\b(not|never|no|nunca|ni|neither|isn't|wasn't|without|sin)\b"),
    ("hypothetical", r"\b(if|would|might|considered|possible|hypothetical|si|iría|posible|pensé|quizá)\b"),
]


def clauses(text):
    start = 0
    for sep in list(BOUNDARY.finditer(text)) + [None]:
        stop = sep.start() if sep else len(text)
        piece = text[start:stop]
        left = start + len(piece) - len(piece.lstrip())
        right = start + len(piece.rstrip())
        if left < right:
            status = next((name for name, rx in STATUS if re.search(rx, piece, re.I)), "candidate")
            yield left, right, status
        start = sep.end() if sep else stop


def supported(text):
    buf = [" "] * len(text)
    for start, end, status in clauses(text):
        if status == "candidate":
            buf[start:end] = text[start:end]
    # Preserve separators so the old reader cannot join separate sentences.
    for sep in BOUNDARY.finditer(text):
        buf[sep.start():sep.end()] = ";" * len(sep.group())
    return "".join(buf)


def anchor(text, fragment):
    if not isinstance(fragment, str) or not fragment.strip():
        raise ValueError("empty anchor")
    hits = list(re.finditer(r"(?<!\w)" + re.escape(fragment) + r"(?!\w)", text))
    if len(hits) != 1:
        raise ValueError("ambiguous or absent anchor")
    a, b = hits[0].span()
    for start, end, status in clauses(text):
        if start <= a and b <= end and status == "candidate":
            full = text[start:end]
            # Do not extend through coordination, enumerations or a second fact.
            if (a, b) != (start, end) and re.search(
                    r"[,:\u2014]|\b(and|but|or|y|pero|o|also|también)\b", full, re.I):
                raise ValueError("unsafe extension")
            return start, end
    raise ValueError("unsupported clause")


def extract(text, answer):
    state = ref.extract(text, answer)
    masked = supported(text)
    for e in state["events"]:
        parts = [re.escape(e[f]) for f in ref.FIELDS]
        pattern = r"(?<!\w)" + r"[^.!?;\d]{1,20}".join(parts) + r"(?!\w)"
        if not re.search(pattern, masked):
            raise ValueError("unsupported inventory triple")
    offsets = {}
    for key in ("detail", "independent_note"):
        a, b = anchor(text, state[key])
        offsets[key] = (a, b)
        state[key] = text[a:b]
    if offsets["detail"] == offsets["independent_note"]:
        raise ValueError("shared span")
    return dict(state, proof=None, offsets=offsets)


def masked(state):
    return dict(state, history=state["history"][:-1] + [supported(state["history"][-1])])


def references(state):
    return [p for p in prior.references(masked(state))
            if state["history"][-1][p["start"]:p["end"]] == p["quote"]]


def options(state):
    events = {e["id"]: {f: e[f] for f in ref.FIELDS} for e in state["events"]}
    refs = references(state)
    if not refs and state["current"] is None:
        return None
    data = dict(detail=state["detail"], previous=events.get(state["current"]),
                prior=state["history"][:-1], latest=state["history"][-1],
                options=[dict(choice=i, event=events[s["event"]])
                         for i, s in enumerate(refs, 1)])
    return prior.RULE + json.dumps(data, ensure_ascii=False)


def apply(state, answer):
    refs = references(state)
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


def sessions(dataset, initial, ask):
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
        for i, state in states.items():
            state["history"].append(threads[i][step])
            text = options(state)
            if text is not None:
                prompts[i] = text
        batch = ask(step, prompts)
        for i, state in states.items():
            answer = batch.get(i)
            skipped += answer is None
            try:
                proof = apply(state, answer)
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
                    if not (0 <= turn <= j and proof in references(
                            dict(state, history=threads[i][:turn+1]))):
                        problem = "unsupported"
                if len(targets) in (7, 8) and j in (1, 3, 4) and proof != records[i][j-1][1]:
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
    return dict(counts), failures, passed, dict(initial=initial, records=records, grounded=grounded, checks=checks)



def archive(panel):
    content = Path("s18-" + panel, "s18.json").read_bytes()
    if sha256(content).hexdigest() != HASHES[panel]:
        raise ValueError("S18 output drift")
    return json.loads(content)


def signature():
    return ref.digest([prior.signature(), HASHES, list(scope_cases()), STATUS, BOUNDARY.pattern])


def preflight():
    prior.preflight()
    failed, total = [], 0
    for name in HASHES:
        baseline = archive(name)
        failed.extend((name,*x) for x in prior.verify(name, baseline))
        total += len(baseline["checks"])
    expected = [("raw",i,j) for i in (2,9) for j in (0,1)]
    expected += [("probe",i,j) for i in (0,2) for j in range(5)]
    if failed != expected or total != 582:
        raise ValueError("S18 baseline changed")
    print("S19 preflight", total, len(failed), signature(), flush=True)


def paired(data, saved, model):
    # Share only identical requests for the same case at the same turn.
    initial = model([prior.EXTRACT + d[0][0] for d in data], 768)
    cache = {}
    def ask(step, prompts):
        keys = {i: (step,i,text) for i,text in prompts.items()}
        missing = [k for k in keys.values() if k not in cache]
        if missing:
            cache.update(zip(missing, model([k[2] for k in missing], 256), strict=True))
        return {i:cache[k] for i,k in keys.items()}
    out = {}
    for arm, source in [("live",initial),("fixed",saved)]:
        if source is None:
            continue
        before = len(cache)
        counts, failures, passed, result = sessions(data, source, ask)
        result.update(counts=counts, failures=failures, passed=passed, unique=len(cache)-before)
        out[arm] = result
    return out


def drift(before, after):
    return [i for i,(a,b) in enumerate(zip(before, after, strict=True)) if a != b]


def evaluate(panel, model):
    if panel in ("old", "fresh"):
        rows, _, prompts, _ = ref.previous.freeze(panel)
        answers = model(prompts,256)
        counts, failures, passed = ref.inspect(panel, answers)
        print("S19 structured", panel, counts, failures, passed)
        return dict(answers=answers, checks=[[k,k not in failures] for k,_,_ in rows]), passed
    data = list(PANEL[panel]())
    baseline = archive(panel) if panel != "scope" else None
    out = paired(data, baseline["initial"] if baseline else None, model)
    if baseline:
        raw = drift(*[[r["text"] for r in arm["initial"]] for arm in out.values()])
        grounded = drift(*[[arm["grounded"].get(i) for i in range(len(data))] for arm in out.values()])
        print("S19 drift",panel,raw,grounded)
    for arm, record in out.items():
        print("S19 result",panel,arm,record["counts"],record["failures"],record["unique"])
        if baseline:
            before = baseline["checks"]
            after = record["checks"]
            if [x[:-1] for x in before] != [x[:-1] for x in after]:
                raise ValueError("unaligned checks")
            print("S19 delta",panel,arm,"wins",sum(not a[-1] and b[-1] for a,b in zip(before,after)),
                  "losses",[a[:-1] for a,b in zip(before,after) if a[-1] and not b[-1]])
        else:
            print("S19 by turn",[sum(ok for i,j,ok in record["checks"] if j == step) for step in range(7)])
            print("S19 by language",[sum(ok for i,j,ok in record["checks"] if i//6 == lang) for lang in (0,1)])
    return out, all(r["passed"] for r in out.values())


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
    Path("s19.json").write_bytes(blob)
    calls = [a for _,batch in log for a in batch]
    print("S19 archive",panel,sha256(blob).hexdigest(),len(calls),
          sum(a["tokens"] for a in calls),round(time.monotonic()-start,3),passed)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
