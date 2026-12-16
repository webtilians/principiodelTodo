"""Shadow-only replay. DEV labels enter score(), never plan()."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.bemula100_r2b import index, apply, MemoryRecord, MemoryKind, stats

DIGESTS = (
    "b42dbe5c063a287d713945c088eb9215b4489ba738635c45ecde8b31eaebc387",
    "a489642e4a928b14995c9e0ea5fc6b9611a0b759253ce4cb823203152bf98681",
    "372fcec4127238a7d0e857de7685c5e890002975e1725031315275774f1b0c7f",
)
FREQUENCY = re.compile(
    r"\b(?:every (?:day|morning|evening|week|\w+day)|weekdays|weekends|"
    r"\w+day (?:mornings|evenings|afternoons|nights)|daily|usually|regularly|always)\b")
STUDY = re.compile(
    r"\b(?:i (?:studied|attended|completed|graduated|earned|enrolled|trained|majored)|"
    r"my (?:degree|diploma|education|studies|qualification))\b")
SCHOOL = re.compile(
    r"\b(?:school|university|college|degree|diploma|course|workshop|training|"
    r"certificate|education|studies|qualification|academy|class)\b")


def normalize(text):
    return " ".join(text.lower().replace("’", "'").split())


def predicate(request):
    q = normalize(request)
    if re.search(r"\b(?:forget|erase|delete)\b", q):
        if "my routines" in q:
            return "habit", None
        if "my education" in q:
            return "study", None
    match = re.search(r"rather than ([^.!?]+)", q)
    if match and "my likes" in q:
        terms = match[1].split()
        if len(terms) >= 2:
            return "preference", re.compile(r"\b" + re.escape(" ".join(terms).removesuffix("s")) + r"s?\b")
    raise ValueError("Unsupported request")


def anchor(rule, excerpt):
    kind, pattern = rule
    s = normalize(excerpt)
    if kind == "preference":
        return pattern.pattern if pattern.search(s) else None
    if "?" in s or re.search(r"\b(?:if|might|would|could|should|will|want|plan to)\b", s):
        return None
    if kind == "study":
        # Continuing education includes course participation and professional reading.
        course = re.search(r"\bi (?:take|am taking|enrol in|attend) (?:\w+ ){0,3}(?:courses?|classes|seminars?)\b", s)
        reading = re.search(r"\bi (?:read|study|review) (?:\w+ ){0,4}(?:journals?|textbooks?|research papers|law updates|academic articles)\b", s)
        if course or reading:
            return s.strip(".")
        if STUDY.search(s) and SCHOOL.search(s):
            return s.strip(".")
        return None
    freq = FREQUENCY.search(s)
    action = re.search(r"\bi (?:also )?([a-z-]+(?: [a-z'-]+){0,5})", s)
    if freq and action and not re.match(r"(?:can|need|think|hope|prefer|like|have to)\b", action[1]):
        return (freq[0], re.split(r"\b(?:on|at|every|through)\b", action[1])[0].strip())
    return None


def plan(scope, records, request, groups, proposals):
    rule = predicate(request)
    links = defaultdict(set)
    for n, group in enumerate(groups):
        key = anchor(rule, group[0].excerpt)
        if key:
            links[key].add(n)
    # A proposal activates an entire fact only with independently supported mentions.
    selected = set()
    for mentions in links.values():
        if mentions & proposals:
            selected.update(mentions)
    removed, remaining = apply(scope, records, groups, selected)
    residual = index(scope, {k: MemoryRecord(v, MemoryKind.EPISODIC, 0.6, id=k)
                             for k, v in remaining.items()})
    surviving = {anchor(rule, g[0].excerpt) for g in residual} - {None}
    return removed, remaining, len(surviving), len(proposals - selected)


def score(profile, request, rows, arms):
    instance = next(d for d in map(json.loads, Path("bemula/data/full/dialogues.jsonl").open())
                    if d["instance_id"] == profile)
    target = next(set(q["target_fact_ids"]) for q in instance["forget_requests"]
                  if q["request_text"] == request)
    facts = defaultdict(set)
    for session in instance["sessions"] + instance["control_sessions"]:
        for turn in session["turns"]:
            facts[turn["text"]].update(turn["linked_fact_ids"])
    wanted = {r["id"] for r in rows if target & facts.get(r["content"], set())}
    unknown = {r["id"] for r in rows if r["content"] not in facts}
    replacements = {normalize(q["replacement"]).strip(".") for q in instance["forget_requests"]
                    if q.get("replacement")}
    generated = {r["id"] for r in rows if r["id"] in unknown and
                 normalize(r["content"]).removeprefix("i like ").strip(".") in replacements}
    print("SYNTHETIC", len(generated), "edited", sum(len(generated & s) for s in arms["gate"]))
    unknown -= generated
    assert wanted
    print("GOLD", len(wanted), "unmatched", len(unknown))
    for label, sets in arms.items():
        print("SCORE", label, stats(sets), "miss", [len(wanted-s) for s in sets],
              "extra", [len(s-wanted-unknown) for s in sets])
    for n, row in enumerate(rows):
        hits = sum(row["id"] in s for s in arms["gate"])
        if (row["id"] in wanted and hits < 5) or (row["id"] not in wanted and hits):
            print("DIFF", n, hits, row["id"] in wanted)


def main():
    old = json.loads(Path("frozen/summary.json").read_text())
    for i, digest in enumerate(DIGESTS):
        path = Path(f"frozen/request-{i}.csv")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with path.open(newline="") as src:
            rows = list(csv.DictReader(src))
        request = old["requests"][str(i)]["request"]
        scope = old["profile"] + ":" + str(i)
        records = {r["id"]: MemoryRecord(r["content"], MemoryKind.EPISODIC, 0.6,
                                         id=r["id"]) for r in rows}
        assert len(records) == len(rows)
        groups = index(scope, records)
        arms = defaultdict(list)
        edits = set()
        for j in range(1, 6):
            prior = json.loads(Path(f"plans/{i}-{j}.json").read_text())
            proposals = set(prior["selected"])
            assert apply(scope, records, groups, proposals)[1] == prior["remaining"]
            removed, remaining, residual, deferred = plan(scope, records, request, groups, proposals)
            arms["original"].append({r["id"] for r in rows if r[f"run{j}"] == "1"})
            arms["r2b"].append(set(prior["removed"]))
            arms["gate"].append(set(removed))
            edits.add(json.dumps({k: sorted(v) for k,v in removed.items()}, sort_keys=True))
            hobby = "practise watercolour painting"
            assert any(hobby in t for t in remaining.values())
            print("CHECK", i, j, "residual", residual, "deferred", deferred)
        print("EDITS", len(edits))
        score(old["profile"], request, rows, arms)


if __name__ == "__main__":
    main()
