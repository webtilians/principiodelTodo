"""Offline only. No new reader calls. Restore S1.6 outputs before scoring."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

from scripts import mam_s16_run as v

HASHES = {
    "old": "5ff272a9f9f8ddc5a53181bb51b9cfd6d3f0da531fce135cee3dad595951ba8a",
    "fresh": "b773ed400e2711bd9cceac2d5f54fdd9ed015681200b2aa333351788c171d694",
    "raw": "cffb7b0b55c05eb8e08b656e2a6f8e42418d98ecfcefc1c4725b39de36799409",
    "probe": "6c5464626e5f9dfe1abcab165f5c9b7494f9c7d67cf1e78895afb3f574a198b4",
}
ARMS = ("baseline", "literal_only", "code_cites", "skip_empty")


def load(panel):
    blob = Path("s16-" + panel, "s16.json").read_bytes()
    if sha256(blob).hexdigest() != HASHES[panel]:
        raise ValueError("archive drift")
    return json.loads(blob)


def admissible(state):
    valid = {}
    for handle, span in sorted(v.choices(state).items(),
                               key=lambda pair: (len(pair[1]["quote"]), pair[1]["start"])):
        key = span["event"]
        answer = dict(text=json.dumps(dict(id=key, cite=handle)), finish="stop")
        _, selected, proof = v.resolve(state, answer)
        if selected == key and proof:
            valid.setdefault(key, proof)
    return valid


def decide(arm, state, answer):
    """Return checked event, invalid flag, skipped-call flag and exact span."""
    if arm == "baseline":
        raw, pick, proof = v.resolve(state, answer)
        return pick, raw != pick, False, proof
    valid = admissible(state)
    if arm == "literal_only":
        key = next(iter(valid)) if len(valid) == 1 else None
        return key, False, False, valid.get(key)
    if arm == "skip_empty" and not valid:
        return None, False, True, None
    if arm not in ("code_cites", "skip_empty"):
        raise ValueError(arm)
    obj = v.ref.strict(answer)
    if not isinstance(obj, dict) or set(obj) != {"id", "cite"}:
        return None, True, False, None
    key = obj["id"]
    if key is None:
        return None, obj["cite"] is not None, False, None
    if not isinstance(key, str) or key not in valid:
        return None, True, False, None
    return key, False, False, valid[key]


def sessions(panel, data, rows):
    initial, records = load(panel)
    batches = iter([initial] + [[records[k][j][3] for k in records] for j in range(5)])
    counts, failures, _, replay = v.sessions(data, lambda ps, cap: next(batches))
    if json.loads(json.dumps(replay)) != [initial, records]:
        raise ValueError("S1.6 drift")
    failed = {(i, j) for i, j, _ in failures}
    if counts["inventory_and_spans"] != len(data) or len(failed) != 4:
        raise ValueError("unexpected baseline")
    for i, (thread, _, _, _, targets) in enumerate(data):
        state = v.ref.extract(thread[0], initial[i])
        for j, text in enumerate(thread):
            state["history"].append(text)
            answer = records[str(i)][j][3]
            decisions = {a: decide(a, state, answer) for a in ARMS}
            state["current"] = decisions["baseline"][0]
            target = targets[j]
            expected = v.ref.digest(dict(zip(v.ref.FIELDS, target)))[:16] if target else None
            for arm, (pick, invalid, skipped, proof) in decisions.items():
                ok = not invalid and pick == expected
                if arm == "baseline" and ok != ((i, j) not in failed):
                    raise ValueError("changed baseline")
                ledger = v.ref.replay(state, pick, expected)
                rows.append(dict(panel=panel, case=i, turn=j, arm=arm, ok=ok, proof=proof,
                                 invalid=invalid, skipped=skipped, lost=not ok and (i,j) not in failed,
                                 won=ok and (i,j) in failed, damage=ledger["damage"],
                                 wrong=pick is not None and pick != expected,
                                 miss=ledger["miss"]))


def main():
    v.preflight()
    rows, protected = [], []
    for panel, n in (("old", 144), ("fresh", 192)):
        answers = load(panel)
        if len(answers) != n or not v.ref.inspect(panel, answers)[2]:
            raise ValueError("structured regression")
        fixtures, _ = v.ref.previous.panel(panel)
        for (k, row, gold), answer in zip(fixtures, answers, strict=True):
            _, pick, status = v.ref.previous.decode(row, answer)
            if pick != gold or status == "invalid":
                raise ValueError(k)
            protected.append((panel, k, True))
    print("S17 structured", len(protected))
    for panel, dataset in [("raw", v.ref.cases()), ("probe", v.probes())]:
        sessions(panel, list(dataset), rows)
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm and r["panel"] == panel]
            stats = {k: sum(r[k] for r in subset) for k in
                     ("ok", "lost", "won", "invalid", "wrong", "miss", "damage", "skipped")}
            print("S17", panel, arm, len(subset), stats,
                  "errors by turn", dict(Counter(r["turn"] for r in subset if not r["ok"])))
    if len(rows) != 360 or len(protected) != 336:
        raise ValueError("incomplete")
    for arm in ARMS:
        passed = all(r["ok"] and not r["damage"] and not r["miss"]
                     for r in rows if r["arm"] == arm)
        print("S17 gate", arm, passed)
    Path("audit.json").write_text(json.dumps(dict(structured=protected, sessions=rows)))


if __name__ == "__main__":
    main()
