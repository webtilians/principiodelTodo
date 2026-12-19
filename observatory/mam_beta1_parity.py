"""MAM-BETA-1 parity: is src/infinito3/mam_beta1_reader.py the same D as PR #388? (docs/MAM_BETA1_PROTOCOL_2026-12-19.md)

The #388 code is read from this repository's git objects at the manifest's commit, file by file (git cat-file, so
no line-ending conversion), into a temporary folder, and every file the manifest lists is checked against its
SHA-256 before anything runs. Nothing is fetched from the network and nothing of #388 enters src/.

P1, differential (no artifacts, no model): every synthetic panel #388 can build from its own sources is run by the
#388 session driver with the #388 router for arm D and, separately, with the transcription; and by the
transcription's own driver (mam_beta1_reader.step). The model is a deterministic stub: extraction answers built from
the panel's own inventory (some truncated on purpose), decision answers chosen by a hash of the prompt among valid,
invalid and malformed signals, under several seeds. Prompts, answers, proofs, journals, failures, counts and route
counters must be identical.

P2, archive: with the folders the #388 audit downloads (trial16-*, s113-verified-inputs and s113-*) in one folder,
the #388 audit is run unchanged except that arm D is the transcription. It rebuilds each of the 14 archives, three
passes each, and asserts equality with what was archived, prompt digest by prompt digest.

    python -m observatory.mam_beta1_parity p1
    python -m observatory.mam_beta1_parity p2 --artifacts DIR

Synthetic data only. No real memory is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "MAM_BETA1_MANIFEST_2026-12-19.json"
SEEDS = (0, 1, 2, 3, 4)


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def materialize(dest: Path) -> str:
    """Write the reference scripts/ of the manifest's commit into dest and verify the listed digests."""
    ref = manifest()["reference"]
    commit = ref["commit"]
    names = _git("ls-tree", "-r", "--name-only", commit, "--", "scripts").decode().split()
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_git("cat-file", "blob", f"{commit}:{name}"))
    for name, expected in ref["sha256_of_git_blobs"].items():
        blob = _git("cat-file", "blob", f"{commit}:{name}")
        actual = hashlib.sha256(blob).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name} at {commit} has SHA-256 {actual}, the manifest says {expected}")
    return commit


def load(dest: Path):
    sys.path.insert(0, str(dest))
    sys.path.insert(1, str(ROOT / "src"))
    from scripts import mam_s116 as s116, mam_s116_policy as policy  # noqa: E402  (reference, from dest)
    from infinito3 import mam_beta1_reader as reader  # noqa: E402
    return s116, policy, reader


def panels(s116):
    """The synthetic panels #388 builds from its own sources, as (name, dataset). Panels that need earlier artifacts
    are left to P2."""
    reader = s116.reader
    v = reader.v
    out = [("multi", list(s116.cases()))]
    for name, build in sorted(v.PANEL.items()):
        try:
            out.append((name, list(build())))
        except (OSError, KeyError, ValueError):
            continue
    out.append(("dispute", list(reader.parent.disputes())))
    from scripts import mam_s112_cases, mam_s113
    out.append(("restored", list(mam_s112_cases.restored())))
    out.append(("contrast", list(mam_s112_cases.contrasts())))
    rows = list(mam_s113.fixtures())
    for kind in ("single", "dual"):
        out.append((kind, [row[-1] for row in rows if row[0] == kind]))
    return [(name, data) for name, data in out if data]


def _answer(obj, finish="stop", raw=None) -> dict:
    return dict(text=raw if raw is not None else json.dumps(obj), finish=finish, tokens=1)


class Stub:
    """A deterministic model. Extraction: the panel's own inventory, detail and note, truncated for one row in seven.
    Decision: a hash of (seed, prompt) picks among unrelated, unclear, conflict, each target, one target too many, a
    wrong type and a truncation; with seed > 0, the option matching the panel's target for that turn half the time."""

    def __init__(self, dataset, fields, extract_prompt, rule, seed):
        self.seed = seed
        self.rule = rule
        self.extraction = {}
        self.gold = {}
        for i, (msgs, events, detail, note, targets) in enumerate(dataset):
            obj = dict(events=[dict(zip(fields, e)) for e in events], detail=detail, preference=note)
            truncated = int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest(), 16) % 7 == 0
            self.extraction[extract_prompt + msgs[0]] = _answer(obj, "length" if truncated else "stop")
            for j, (message, target) in enumerate(zip(msgs, targets)):
                self.gold[(detail, message)] = dict(zip(fields, target)) if target else None
        self.calls = Counter()

    def __call__(self, prompts, cap):
        out = []
        for prompt in prompts:
            self.calls[cap] += 1
            if cap == 768:
                out.append(self.extraction[prompt])
                continue
            data = json.loads(prompt[len(self.rule):])
            n = len(data["options"])
            h = int(hashlib.sha256(f"{self.seed}:{prompt}".encode()).hexdigest(), 16)
            gold = self.gold.get((data["detail"], data["latest"]), "unknown")
            if self.seed and h % 2 == 0 and gold != "unknown":
                chosen = next((f"target:{o['choice']}" for o in data["options"] if o["event"] == gold), None)
                out.append(_answer(dict(signal=chosen or ("conflict" if gold is None else "unclear"))))
                continue
            menu = ["unrelated", "unclear", "conflict"] + [f"target:{k}" for k in range(1, n + 2)]
            pick = (h >> 8) % (len(menu) + 2)
            if pick == len(menu):
                out.append(_answer(None, raw='{"signal": 3}'))
            elif pick == len(menu) + 1:
                out.append(_answer(dict(signal="unclear"), finish="length"))
            else:
                out.append(_answer(dict(signal=menu[pick])))
        return out


def _reference_run(s116, policy_obj, dataset, model):
    reader = s116.reader
    initial = model([reader.v.prior.EXTRACT + d[0][0] for d in dataset], 768)
    asked = []

    def ask(step, prompts):
        asked.append([step, sorted((i, hashlib.sha256(p.encode()).hexdigest()) for i, p in prompts.items())])
        return dict(zip(prompts, model(list(prompts.values()), 256), strict=True)) if prompts else {}

    counts, failures, passed, out = reader.sessions(dataset, initial, ask, True, policy_obj)
    return json.loads(json.dumps(dict(counts=counts, failures=failures, passed=passed, out=out, asked=asked,
                                      routes=dict(policy_obj.routes))))


def _isolated_driver(reader_mod, dataset, model, extract_prompt):
    """The transcription's own driver (mam_beta1_reader.step), shaped like the #388 output for comparison."""
    initial = model([extract_prompt + d[0][0] for d in dataset], 768)
    router = reader_mod.Router()
    states, records, invalid = {}, {}, {}
    for i, (d, a) in enumerate(zip(dataset, initial, strict=True)):
        try:
            states[i] = reader_mod.extract(d[0][0], a)
            records[i] = []
        except ValueError as error:
            invalid[i, 0] = str(error)
    asked = []
    for step in range(len(dataset[0][0])):
        hashes = []
        for i in sorted(states):
            seen = {}

            def ask(prompt, i=i, seen=seen):
                hashes.append((i, hashlib.sha256(prompt.encode()).hexdigest()))
                seen["answer"] = model([prompt], 256)[0]
                return seen["answer"]

            states[i], proof, bad = reader_mod.step(router, states[i], dataset[i][0][step], ask)
            records[i].append([seen.get("answer"), proof])
            if bad:
                invalid[i, step] = bad
        asked.append([step, sorted(hashes)])
    journal = {i: s.get("journal", []) for i, s in states.items()}
    return json.loads(json.dumps(dict(records=records, journal=journal, asked=asked, routes=dict(router.routes),
                                      invalid=sorted([list(k), v] for k, v in invalid.items()))))


# Every keyword of D's patterns (BLOCK, OPEN, WITHDRAWN, SETTLED, BRIDGE, EXCLUSIVE, NEGATIVE, DENY, POINTER,
# ORDINAL, STATUS, JOIN, SPLIT and RELATION's connectors), each tried before, inside and after a relation.
PROBE_WORDS = (
    "?", "¿", "no", "not", "never", "ni", "sin", "if", "si", "would", "maybe", "perhaps", "could", "might", "quizá",
    "puede", "duda", "posible", "guess", "dispute", "instead", "another", "other", "or", "o", "either", "contradice",
    "versión", "según", "creo", "unless", "except", "salvo", "conflicting", "incompatible", "unresolved", "disagree",
    "still disputed", "cannot tell", "not yet confirmed", "sin resolver", "en disputa", "contradictorios",
    "discrepan", "no sé", "no está confirmado", "sigo sin", "cancelled", "called off", "scrapped", "withdrawn",
    "revoked", "cancelada", "anuló", "suspende", "correction", "corrected", "supersedes", "voids", "expired",
    "confirmed", "verified", "final", "only valid", "signed", "settled", "audit complete", "alone",
    "binding amendment", "rectificación", "corrección", "definitivo", "firmada", "vigente", "caducó", "sustituye",
    "verificado", "confirmada", "oficial", "zanja", "valida", "cotejados", "revisadas", "revision", "verified by",
    "settles", "acta", "orden", "cambio oficial", "only", "sole", "solo", "única", "nunca", "neither", "esa", "ese",
    "allí", "ahí", "that one", "that's", "there", "they've", "first", "second", "third", "middle", "last",
    "primera", "segundo", "tercera", "último", "ruled out", "descartado", "without", "considered", "hypothetical",
    "iría", "pensé", "and", "but", "y", "pero", "sino", "y es oficial", "and it is official", "mentioned", "dije",
    "lista", "excepto", ",", ";", ".", "—", "also", "también", "isn't", "wasn't",
)


def probes(dataset, fields, limit=4):
    """(state, message) pairs: each keyword around a relation between a panel's detail and each of its venues, in
    states with no binding, a binding and pending alternatives."""
    from infinito3 import mam_beta1_reader as reader_mod

    for msgs, events, detail, note, _ in dataset[:limit]:
        answer = _answer(dict(events=[dict(zip(fields, e)) for e in events], detail=detail, preference=note))
        try:
            base = reader_mod.extract(msgs[0], answer)
        except ValueError:
            continue
        base["history"] = [msgs[0]]
        subject = detail.split()[-1]
        # A subject of another family: a second clause about it must not stop a binding, unless a keyword does.
        aside = "parking" if not reader_mod.topics("parking") & reader_mod.topics(detail) else "breakfast"
        for k, event in enumerate(base["events"]):
            venue, other = event["venue"], base["events"][(k + 1) % len(base["events"])]["venue"]
            for word in PROBE_WORDS:
                for template in ("{w} {s} at {v}.", "{s} at {v} {w}.", "{s} en {v}, {w} {o}.", "{s} for {v}. {w}",
                                 "{v} for {s} {w} {o}.", "La {s} es en {v} {w}.", "{w} that one, {s}.",
                                 "{s} at {v} and {o} {w}.", "{s} at {v}, {w} {t} at {o}.",
                                 "{s} at {v}. {w} {t} at {o}.", "{t} at {o} {w}, {s} at {v}.",
                                 "{s} at {v}; {t} at {o} {w}"):
                    message = template.format(w=word, s=subject, v=venue, o=other, t=aside)
                    for variant in ("empty", "bound", "pending"):
                        state = json.loads(json.dumps(base))
                        if variant != "empty":
                            start = msgs[0].index(other)
                            proof = dict(turn=0, start=start, end=start + len(other), quote=other,
                                         event=base["events"][(k + 1) % len(base["events"])]["id"])
                            state["proof"], state["current"] = proof, proof["event"]
                            if variant == "pending":
                                state["pending"] = [proof]
                                state["proof"], state["current"] = None, None
                        state["history"] = state["history"] + [message]
                        yield state


def _probe_outcome(router, state, answers):
    out = []
    try:
        plan = router.plan(json.loads(json.dumps(state)))
    except Exception as error:  # a crash must also be the same crash
        return [["plan-error", type(error).__name__, str(error)]]
    out.append(["plan", plan[0], plan[1], plan[2]])
    for answer in answers:
        copy = json.loads(json.dumps(state))
        try:
            plan = router.plan(copy)
            result = router.decide(copy, plan, None if plan[1] is None else answer)
            out.append(["decide", result, copy.get("journal"), copy.get("pending")])
        except (ValueError, AssertionError) as error:
            out.append(["decide-error", type(error).__name__, str(error)])
    return json.loads(json.dumps(out))


def probe_parity(s116, policy, reader_mod, fields, limit=4) -> Counter:
    answers = [_answer(dict(signal=s)) for s in ("unrelated", "unclear", "conflict", "target:1", "target:2",
                                                 "target:3")]
    totals = Counter()
    for _, dataset in (("multi", list(s116.cases())),):
        for state in probes(dataset, fields, limit):
            want = _probe_outcome(policy.Router("D"), state, answers)
            got = _probe_outcome(reader_mod.Router(), state, answers)
            totals["probes"] += 1
            totals["route_" + str(want[0][1])] += 1
            if want != got:
                totals["mismatches"] += 1
    return totals


def p1(quick: bool = False) -> int:
    """quick: two seeds, three panels and one conversation of probes (the test suite's form)."""
    with tempfile.TemporaryDirectory(prefix="mam_beta1_ref_") as tmp:
        commit = materialize(Path(tmp))
        s116, policy, reader_mod = load(Path(tmp))
        ref_reader = s116.reader
        assert reader_mod.RULE == ref_reader.v.prior.RULE and reader_mod.EXTRACT == ref_reader.v.prior.EXTRACT
        fields = ref_reader.ref.FIELDS
        totals = Counter()
        mismatches = []
        groups = []
        for name, rows in panels(s116):
            if quick and name not in ("multi", "dispute", "single"):
                continue
            for size in sorted({len(d[0]) for d in rows}):  # one session run per conversation length, as #388 does
                groups.append((f"{name}/{size}", [d for d in rows if len(d[0]) == size]))
        totals["panels"] = len({name.split("/")[0] for name, _ in groups})
        for name, dataset in groups:
            for seed in SEEDS[:2] if quick else SEEDS:
                def fresh():
                    return Stub(dataset, fields, reader_mod.EXTRACT, reader_mod.RULE, seed)

                want = _reference_run(s116, policy.Router("D"), dataset, fresh())
                got = _reference_run(s116, reader_mod.Router(), dataset, fresh())
                own = _isolated_driver(reader_mod, dataset, fresh(), reader_mod.EXTRACT)
                same_harness = want == got
                same_driver = (own["records"] == want["out"]["records"] and own["journal"] == want["out"]["journal"]
                               and own["asked"] == want["asked"] and own["routes"] == want["routes"]
                               and len(own["invalid"]) == want["counts"].get("invalid", 0))
                totals["runs"] += 1
                totals["tracks"] += len(dataset)
                totals["steps"] += sum(len(r) for r in want["out"]["records"].values())
                totals["prompts"] += sum(len(h) for _, h in want["asked"])
                for route, count in want["routes"].items():
                    totals["route_" + route] += count
                totals["invalid"] += want["counts"].get("invalid", 0)
                if not (same_harness and same_driver):
                    mismatches.append([name, seed, same_harness, same_driver])
        probed = probe_parity(s116, policy, reader_mod, fields, 1 if quick else 4)
        if probed["mismatches"]:
            mismatches.append(["probes", probed["mismatches"]])
        print(json.dumps(dict(reference=commit, identical=not mismatches, groups=[name for name, _ in groups],
                              totals=dict(sorted(totals.items())),
                              probes=dict(sorted(probed.items())), mismatches=mismatches), indent=1))
        return 0 if not mismatches and totals["runs"] and probed["probes"] else 1


def p2(artifacts: Path) -> int:
    hashes = manifest()["artifacts_for_P2"]["trial16"]["s116_json_sha256"]
    with tempfile.TemporaryDirectory(prefix="mam_beta1_ref_") as tmp:
        commit = materialize(Path(tmp))
        s116, policy, reader_mod = load(Path(tmp))
        from scripts import mam_s116_audit as audit

        reference_router = policy.Router
        s116.Router = lambda arm: reader_mod.Router() if arm == "D" else reference_router(arm)
        os.chdir(artifacts)
        audit.audit(hashes)  # asserts every rebuilt run equals the archive, all arms, three passes
        print(json.dumps(dict(reference=commit, archive_parity=True, panels=len(hashes))))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("p1", "p2"))
    parser.add_argument("--artifacts", type=Path, help="folder with trial16-*, s113-verified-inputs and s113-* (P2)")
    parser.add_argument("--quick", action="store_true", help="P1 on fewer seeds, panels and probes")
    args = parser.parse_args(argv)
    if args.check == "p2":
        if not args.artifacts:
            parser.error("p2 needs --artifacts")
        return p2(args.artifacts.resolve())
    return p1(args.quick)


if __name__ == "__main__":
    raise SystemExit(main())
