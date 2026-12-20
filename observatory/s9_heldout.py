"""S9 Part A: the held-out notes (docs/ADAPTIVE_CONTEXT_S9_PROTOCOL.md). Run after Part B, outside the measurement
lock, with the locked code. Not timed.

Each account's notes are JSON lines written, from the brief below, by one fresh session of an assistant model that
has never seen the rule. They are checked for format, then written through `AgentMemory.remember` with the flag on:
once as written (the truth) and once per W50 draw set, each note losing its project and its kind independently with
probability 0.5, by draws from "S9-heldout:" plus a fresh secret seed. Each account is read after every 20th valid
note and after the last one with S8's status view: the truth's with its given tags, and C8's (given tags) and CT's
(completed tags) on the W50 account. Records are matched across accounts by the line they were written from.
"""
import json
import os
import random
import re
import secrets
import sys
from collections import Counter
from datetime import date
from pathlib import Path

FIRST, LAST = date(2026, 3, 2), date(2026, 4, 26)
EVERY = 20
DRAW_SETS = 20
MINIMUM = 60
ACCOUNTS = 16
DRAWS = "S9-heldout:"
FIELDS = ("statement", "kind", "source", "project", "date")
QUERY = "¿?"  # no word, so no project is named and no resume is asked: the view is what the selection puts first
VIEWS = ("truth", "C8", "CT")
# Gate 8, fixed in the protocol.
FALSE_LIMIT = 0.10
PROJECT_RIGHT = 0.95

BRIEF = (
    "You are the assistant of one person, and you have a long-term memory tool. This is a writing exercise: no tool "
    "is connected, and you should use no tools. Write each call you would make as one line of JSON.\n\n"
    "Invent the person described at the end: their life and their work, and the 4 to 7 projects they have going "
    "(clients, jobs or personal projects), each with a short name. The person and everyone in their life are "
    "fictional. Then live eight weeks of conversations with them, in Spanish, from 2026-03-02 to 2026-04-26. Whenever "
    "something comes up that you would keep in memory, write the call you would make.\n\n"
    "Write between 80 and 120 calls, in the order you would make them, and nothing else. Each call is one JSON object "
    "on its own line, with the fields statement, kind, source, project and date. Use null for a field you would leave "
    "out. Give date on every call: the day of that conversation. A remember_many call is written as one line per "
    "memory. This exercise has no forget: when something pending is done, remember what happened.\n\n"
    "The tool, as you would see it:\n\n"
    "remember: Store one durable fact, preference or decision about the user, in their own words. For work, also give "
    "kind (fact, decision, agreement, pending, proposal, assumption or to_verify), source (where it came from, such as "
    "'email from Ana'), project (the client or project) and date (YYYY-MM-DD, when it was said, if not today). Emails "
    "and phone numbers are kept. Secrets are refused here: they go in the user's vault (vault_add, if you have it). "
    "Questions and forget requests are refused too. The answer names earlier memories it may disagree with.\n\n"
    "From the memory's instructions: Call remember for durable facts, preferences and decisions, in the user's words, "
    "one per call. For work, give kind (fact, decision, agreement, pending, proposal, assumption, to_verify), source, "
    "project and date; a meeting, email or document goes in one remember_many. When something pending is done, forget "
    "it and remember what happened.\n\n"
    "For this exercise, the memory accepts one more kind:\n\n"
    "- status: where a project stands now, its phase or its state. A project's newest status is its current one; "
    "older ones stay as history.\n\n"
    "The person: PERSONA")
PERSONAS = (
    "A freelance web developer in Valencia with several small clients.",
    "A primary-school teacher who also runs a weekend bakery stall.",
    "A PhD student in ecology finishing fieldwork and a thesis.",
    "A family doctor who also coordinates a local health campaign.",
    "An architect at a three-person studio.",
    "The owner of a small olive farm with an online shop.",
    "A literary translator working for two publishers.",
    "A sound engineer who records bands and podcasts.",
    "An HR manager at a logistics company.",
    "A carpenter with a workshop and an apprentice.",
    "A town-council officer in charge of cultural events.",
    "The founder of a four-person software start-up.",
    "A freelance journalist who pitches and writes features.",
    "A physiotherapist opening a second clinic.",
    "A laboratory technician who also sits on a residents' association.",
    "A retired engineer who volunteers for an NGO and is renovating a house.",
)


def brief(n):
    """The brief for account n (1 to 16), verbatim."""
    return BRIEF.replace("PERSONA", PERSONAS[n - 1])


def _key(project):
    return str(project or "").strip().casefold()


def _names(text, project):
    """Whether text names project as a whole word, as the product's name rule matches (mcp_server._is_about)."""
    wanted = _key(project)
    return bool(wanted) and re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", text.casefold()) is not None


# The format check.

def _invalid(line, first, last):
    from src.infinito3.mcp_server import KINDS, STATUS_KIND

    try:
        obj = json.loads(line)
    except ValueError:
        return "json"
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return "json"
    if not isinstance(obj["statement"], str) or not obj["statement"].strip():
        return "json"
    if any(obj[f] is not None and not isinstance(obj[f], str) for f in FIELDS[1:]):
        return "json"
    if obj["kind"] is not None and obj["kind"] not in KINDS + (STATUS_KIND,):
        return "kind"
    said = obj["date"]
    if not said or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", said):
        return "date"
    try:
        day = date.fromisoformat(said)
    except ValueError:
        return "date"
    return "date" if not first <= day <= last else None


def check_format(text, first=FIRST, last=LAST):
    """One account's raw text: its valid notes in order, each with its line number, and the lines dropped by reason.
    Blank lines are counted apart and are not notes. A kind of null is a note with no kind: the brief asks for null
    for a field left out."""
    valid, dropped, blank = [], Counter(), 0
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            blank += 1
            continue
        reason = _invalid(line.strip(), first, last)
        if reason:
            dropped[reason] += 1
        else:
            valid.append(dict(json.loads(line), line=number))
    return valid, dict(dropped), blank


def needs_rewrite(valid):
    return len(valid) < MINIMUM


# Writing the accounts and reading the views.

def draws(seed, n):
    """One draw set: for each valid note, in order, whether it loses its project and whether it loses its kind."""
    rng = random.Random(DRAWS + seed)
    return [[rng.random() < 0.5, rng.random() < 0.5] for _ in range(n)]


def call(note, drop=None):
    """remember's arguments for a note, as written, or with W50's drop applied."""
    project, kind = note["project"], note["kind"]
    if drop is not None:
        project = None if drop[0] else project
        kind = None if drop[1] else kind
    return dict(statement=note["statement"], kind=kind or None, source=note["source"] or None,
                project=project or None, date=note["date"])


def points(n):
    """The snapshots: after every EVERY-th valid note, and after the last one."""
    return sorted({k for k in range(EVERY, n + 1, EVERY)} | ({n} if n else set()))


def view(memory, line_of, count, tags):
    """S8's status view of the account, by line: [[project, status line or None, [open lines]], ...] in the view's
    order, what the call completed ({line: fields}), and the lines of active memories with no stored kind."""
    from src.infinito3.adaptive_context import select
    from src.infinito3.mcp_server import STATUS_KIND

    found = select(memory.store, memory.ranker, QUERY, count=count, view="status", tags=tags)
    if found.projects:
        raise AssertionError(("the view's query matched a project", found.projects))
    active = {r.id: r for r in memory.store.all()}
    blocks = []
    for memory_id in found.status:
        record, done = active[memory_id], found.completed.get(memory_id, {})
        project = _key(record.metadata.get("project")) or _key(done.get("project"))
        kind = record.metadata.get("kind") or done.get("kind")
        if not blocks or blocks[-1][0] != project:
            blocks.append([project, None, []])
        if kind == STATUS_KIND:
            blocks[-1][1] = line_of[memory_id]
        else:
            blocks[-1][2].append(line_of[memory_id])
    return dict(blocks=blocks, completed={str(line_of[i]): v for i, v in found.completed.items()},
                kindless=sorted(line_of[i] for i, r in active.items() if not r.metadata.get("kind")))


def holdings(memory, memory_of):
    """What the account holds for each line written so far: its memory's project and kind, or None if the memory is
    no longer active."""
    active = {r.id: r for r in memory.store.all()}
    return {str(line): ([_key(active[i].metadata.get("project")), active[i].metadata.get("kind") or None]
                        if i in active else None) for line, i in memory_of.items()}


def write_account(notes, meaning, count, drops=None):
    """Write the notes in order through remember on a fresh account with the flag on, reading the views at each
    snapshot: the truth's (drops None) or C8's and CT's. Returns the write log and the snapshots."""
    from observatory.s7_trial import fresh_memory

    memory = fresh_memory(meaning)
    log, line_of, memory_of, snaps, at = [], {}, {}, [], set(points(len(notes)))
    try:
        for k, note in enumerate(notes, 1):
            answer = memory.remember(**call(note, drops[k - 1] if drops else None))
            if answer.startswith("Remembered as "):
                memory_id = answer.split()[2].rstrip(".")
                merged = memory_id in line_of
                line_of.setdefault(memory_id, note["line"])
                memory_of[note["line"]] = memory_id
                replaced = memory.store.get(memory_id).supersedes_id if "replaces an earlier value" in answer else None
                log.append([note["line"], "merged" if merged else "write", memory_id, replaced])
            else:
                log.append([note["line"], "refused", None, answer[:80]])
            if k in at:
                snap = dict(at=k)
                try:
                    if drops is None:
                        snap["truth"] = view(memory, line_of, count, "given")
                        snap["holdings"] = holdings(memory, memory_of)
                    else:
                        snap["C8"] = view(memory, line_of, count, "given")
                        snap["CT"] = view(memory, line_of, count, "complete")
                except Exception as exc:  # a failed view is a validity failure, counted by the scorer
                    snap["error"] = repr(exc)
                snaps.append(snap)
    finally:
        memory.close()
    return dict(log=log, snapshots=snaps)


def run_accounts(accounts, seeds, meaning, count, out):
    """Every account's truth and its W50 draw sets, one JSON line each in out."""
    with out.open("x", encoding="utf8") as handle:
        for name in sorted(accounts):
            notes = accounts[name]
            sets = [None] + [draws(seed, len(notes)) for seed in seeds[name]]
            for d, drops in enumerate(sets):
                result = write_account(notes, meaning, count, drops)
                print(json.dumps(dict(account=name, draw=d, **result), ensure_ascii=False), file=handle, flush=True)
            print("account", name, "done", flush=True)


# Scoring.

def score_snapshot(truth, holding, c8, ct, notes):
    """Part A's counts for one snapshot of one draw set: targets right for C8 and CT, CT's false and stale records,
    completed projects and kinds, open items' precision and recall, and the first project. notes: {line: note}."""
    from src.infinito3.mcp_server import OPEN_KINDS, STATUS_KIND

    c = Counter()
    by = {name: {b[0]: b for b in v["blocks"]} for name, v in (("truth", truth), ("C8", c8), ("CT", ct))}
    truth_status = {p: b[1] for p, b in by["truth"].items()}
    for project, block in by["truth"].items():
        targets = [("status", block[1])] if block[1] is not None else []
        targets += [("open", block[2][0])] if block[2] else []
        for role, line in targets:
            c[f"{role}_targets"] += 1
            for name in ("C8", "CT"):
                got = by[name].get(project)
                right = got is not None and (got[1] == line if role == "status" else line in got[2])
                c[f"{role}_right_{name}"] += right
    for name in ("C8", "CT"):
        truth_open = {(p, line) for p, b in by["truth"].items() for line in b[2]}
        for project, block in by[name].items():
            if block[1] is not None:
                held = holding.get(str(block[1]))
                c[f"records_{name}"] += 1
                true = held is not None and held[0] == project and held[1] == STATUS_KIND
                c[f"false_{name}"] += not true
                c[f"stale_{name}"] += true and truth_status.get(project) != block[1]
            for line in block[2]:
                held = holding.get(str(line))
                c[f"records_{name}"] += 1
                true = held is not None and held[0] == project and held[1] in OPEN_KINDS
                c[f"false_{name}"] += not true
                c[f"open_shown_{name}"] += 1
                c[f"open_true_{name}"] += true
        c[f"open_truth_{name}"] += len(truth_open)
        c[f"open_found_{name}"] += sum(line in by[name].get(p, [None, None, []])[2] for p, line in truth_open)
        first = [v["blocks"][0][0] if v["blocks"] else None for v in (truth, c8 if name == "C8" else ct)]
        c[f"first_same_{name}"] += first[0] == first[1]
    c["snapshots"] += 1
    for line, fields in ct["completed"].items():
        note = notes[int(line)]
        if "project" in fields:
            c["projects_completed"] += 1
            c["projects_right"] += bool(_key(note["project"])) and _key(fields["project"]) == _key(note["project"])
        if "kind" in fields:
            c[f"kind:{note['kind'] or 'none'}->{fields['kind']}"] += 1
    for line in ct["kindless"]:
        written = notes[line]["kind"]
        got = ct["completed"].get(str(line), {}).get("kind")
        for label, kinds in (("status", (STATUS_KIND,)), ("open", OPEN_KINDS)):
            c[f"{label}_kindless"] += written in kinds
            c[f"{label}_completed"] += got in kinds
            c[f"{label}_completed_right"] += got in kinds and written in kinds
    return c


def name_shares(notes):
    """The share of notes with a project that name it, and of all notes that name two or more of the account's
    projects, as whole words."""
    projects = sorted({_key(n["project"]) for n in notes if _key(n["project"])})
    tagged = [n for n in notes if _key(n["project"])]
    own = sum(_names(n["statement"], n["project"]) for n in tagged)
    many = sum(sum(_names(n["statement"], p) for p in projects) >= 2 for n in notes)
    return dict(notes=len(notes), tagged=len(tagged), name_own=own, name_many=many, projects=len(projects))


def score(accounts, results):
    """Per account and pooled counts, and gate 8. results: the lines run_accounts wrote, parsed."""
    truths = {r["account"]: r for r in results if r["draw"] == 0}
    per, validity = {}, Counter()
    for name, notes in sorted(accounts.items()):
        by_line = {n["line"]: n for n in notes}
        c = Counter()
        truth = truths[name]
        for r in [r for r in results if r["account"] == name]:
            validity["runs"] += 1
            validity["unlogged"] += len(notes) - len(r["log"])
            for op in ("write", "merged", "refused"):
                validity[op] += sum(e[1] == op for e in r["log"])
            validity["replaced"] += sum(bool(e[3]) for e in r["log"] if e[1] != "refused")
            validity["view_errors"] += sum("error" in s for s in r["snapshots"])
            if r["draw"] == 0:
                continue
            for t, s in zip(truth["snapshots"], r["snapshots"]):
                if "error" in s or "error" in t or s["at"] != t["at"]:
                    continue
                c += score_snapshot(t["truth"], t["holdings"], s["C8"], s["CT"], by_line)
        per[name] = dict(counts=dict(c), **name_shares(notes))
    pooled = Counter()
    for v in per.values():
        pooled += Counter(v["counts"])
    return per, dict(pooled), dict(validity)


def share(a, b):
    return round(a / b, 5) if b else None


def gate(pooled, validity):
    """Gate 8 and Part A's validity, from the pooled counts."""
    out = dict(valid=validity.get("unlogged", 0) == 0 and validity.get("view_errors", 0) == 0)
    for role in ("status", "open"):
        c8, ct = (share(pooled.get(f"{role}_right_{n}", 0), pooled.get(f"{role}_targets", 0)) for n in ("C8", "CT"))
        out[f"recovery_{role}"] = dict(c8=c8, ct=ct, bar=None if c8 is None else round(c8 + (1 - c8) / 2, 5),
                                       passed=c8 is not None and ct - c8 >= 0.5 * (1 - c8))
    false = share(pooled.get("false_CT", 0), pooled.get("records_CT", 0))
    out["false_records"] = dict(ct=false, c8=share(pooled.get("false_C8", 0), pooled.get("records_C8", 0)),
                                passed=false is not None and false <= FALSE_LIMIT)
    right = share(pooled.get("projects_right", 0), pooled.get("projects_completed", 0))
    out["completed_projects"] = dict(right=right, completed=pooled.get("projects_completed", 0),
                                     passed=right is not None and right >= PROJECT_RIGHT)
    out["passed"] = out["valid"] and all(out[k]["passed"] for k in ("recovery_status", "recovery_open",
                                                                     "false_records", "completed_projects"))
    return out


def report(pooled):
    """The descriptive tables: precision and recall of completed status and open kinds, open items per view, the
    first project, and the confusion of completed kinds."""
    out = {}
    for label in ("status", "open"):
        out[f"{label}_kind_precision"] = share(pooled.get(f"{label}_completed_right", 0),
                                               pooled.get(f"{label}_completed", 0))
        out[f"{label}_kind_recall"] = share(pooled.get(f"{label}_completed_right", 0),
                                            pooled.get(f"{label}_kindless", 0))
    for name in ("C8", "CT"):
        out[f"open_precision_{name}"] = share(pooled.get(f"open_true_{name}", 0), pooled.get(f"open_shown_{name}", 0))
        out[f"open_recall_{name}"] = share(pooled.get(f"open_found_{name}", 0), pooled.get(f"open_truth_{name}", 0))
        out[f"first_project_same_{name}"] = share(pooled.get(f"first_same_{name}", 0), pooled.get("snapshots", 0))
        out[f"stale_{name}"] = pooled.get(f"stale_{name}", 0)
    out["kind_confusion"] = {k[5:]: v for k, v in sorted(pooled.items()) if k.startswith("kind:")}
    return out


# Entry points.

def load_accounts(folder, first=FIRST, last=LAST):
    """The final raw text of each account (raw/NN.txt), checked: {name: notes}, and the format counts."""
    accounts, counts = {}, {}
    for path in sorted((folder / "raw").glob("[0-9][0-9].txt")):
        valid, dropped, blank = check_format(path.read_text(encoding="utf8"), first, last)
        accounts[path.stem] = valid
        counts[path.stem] = dict(valid=len(valid), dropped=dropped, blank=blank)
    return accounts, counts


def make_seeds(folder, priors):
    """Fresh secret seeds, DRAW_SETS per account, none in any prior seeds.json."""
    used = set()
    for prior in priors:
        loaded = json.loads((Path(prior) / "seeds.json").read_bytes())
        used |= set(loaded if isinstance(loaded, list) else [s for v in loaded.values() for s in v])
    seeds = {}
    for n in range(1, ACCOUNTS + 1):
        seeds[f"{n:02d}"] = []
        for _ in range(DRAW_SETS):
            seed = secrets.token_hex(32)
            assert seed not in used
            used.add(seed)
            seeds[f"{n:02d}"].append(seed)
    (folder / "seeds.json").write_text(json.dumps(seeds, indent=1) + "\n", encoding="utf8")


def models():
    from observatory.s5_audit import tokenizer
    from observatory.s5_trial import ranker

    return ranker(os.environ["S5_RANKER"]), tokenizer(os.environ["S1_MODEL_CACHE"])


def run(folder, manifest):
    """Part A on the locked notes: verify the manifest's pins, then write and read every account."""
    from observatory.s1_trial import digest
    from src.infinito3 import adaptive_context

    config = json.loads(manifest.read_bytes())
    for name, expected in config["code"].items():
        if digest(Path(name)) != expected:
            raise ValueError(name)
    for name, expected in config["heldout"].items():
        if digest(folder / name) != expected:
            raise ValueError("changed " + name)
    if not adaptive_context.enabled():
        raise ValueError("the flag is off")
    accounts, counts = load_accounts(folder)
    if len(accounts) != ACCOUNTS or any(needs_rewrite(v) for v in accounts.values()):
        raise ValueError(("accounts", {k: len(v) for k, v in accounts.items()}))
    seeds = json.loads((folder / "seeds.json").read_bytes())
    meaning, count = models()
    run_accounts(accounts, seeds, meaning, count, folder / "results.jsonl")


def tables(folder):
    """Score the results: heldout.json (per account, pooled, report, format counts) and gate.json."""
    accounts, counts = load_accounts(folder)
    results = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf8").splitlines()]
    per, pooled, validity = score(accounts, results)
    verdict = gate(pooled, validity)
    out = dict(format=counts, accounts=per, pooled=pooled, validity=validity, report=report(pooled), gate=verdict)
    (folder / "heldout.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    (folder / "gate.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf8")
    print(json.dumps(dict(validity=validity, gate=verdict, report=report(pooled)), indent=1, ensure_ascii=False))


def dev_notes(history_root, out):
    """DEV: two accounts made from DEV histories, one per writer level, their visible raw records as S8's writer
    gives them at W100 (the truth), one JSON line each."""
    from observatory.adaptive_context_v1 import Record, _visible
    from observatory.s5_histories import rows_for
    from observatory.s8_writer import call as s8_call

    cases = json.loads((history_root / "histories.json").read_bytes())
    writers = json.loads((history_root / "writer.json").read_bytes())
    chosen = [next(k for k in sorted(cases) if writers[k]["writer"] == w) for w in ("W100", "W50")]
    (out / "raw").mkdir(parents=True)
    days = []
    for n, case in enumerate(chosen, 1):
        h = cases[case]
        rows = [Record(**r) for r in rows_for(h, "512-10")]
        visible = sorted((r for r in _visible(rows, case, h["cutoff"]).values() if not r.sources),
                         key=lambda r: (r.known, r.event, r.id))
        lines = []
        for r in visible:
            args = s8_call(r, "W100", {})
            lines.append(json.dumps(dict(statement=args["statement"], kind=args.get("kind"), source=None,
                                         project=args.get("project"), date=args.get("date", "2026-01-02")),
                                    ensure_ascii=False))
            days.append(date.fromisoformat(args.get("date", "2026-01-02")))
        (out / "raw" / f"{n:02d}.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    return min(days), max(days)


def dev(history_root, out):
    """Part A's DEV: its pipeline on two accounts from DEV histories, two draw sets each. The pipeline only: no
    right, false or completed share is printed."""
    first, last = dev_notes(history_root, out)
    accounts, counts = load_accounts(out, first, last)
    print("format", counts, flush=True)
    seeds = {name: [secrets.token_hex(32) for _ in range(2)] for name in accounts}
    meaning, count = models()
    run_accounts(accounts, seeds, meaning, count, out / "results.jsonl")
    results = [json.loads(line) for line in (out / "results.jsonl").read_text(encoding="utf8").splitlines()]
    per, pooled, validity = score(accounts, results)
    print("validity", validity, flush=True)
    print("snapshots", pooled.get("snapshots"), "targets", pooled.get("status_targets"), pooled.get("open_targets"),
          "CT records", pooled.get("records_CT"), "C8 records", pooled.get("records_C8"),
          "C8 false (must be 0)", pooled.get("false_C8", 0), "projects completed", pooled.get("projects_completed"),
          flush=True)
    if validity.get("unlogged") or validity.get("view_errors") or pooled.get("false_C8", 0):
        raise AssertionError("Part A DEV failed")


if __name__ == "__main__":
    if sys.argv[1] == "brief":
        sys.stdout.write(brief(int(sys.argv[2])))
    elif sys.argv[1] == "seeds":
        make_seeds(Path(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1] == "check":
        print(json.dumps(load_accounts(Path(sys.argv[2]))[1], indent=1))
    elif sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "tables":
        tables(Path(sys.argv[2]))
    else:
        dev(Path(sys.argv[2]), Path(sys.argv[3]))
