"""The day's review, and the hourly tick that decides whether one is due.

tick() is what the scheduled task runs every hour. It does nothing while the engine is paused or another run holds
the lock. Once the local clock passes review_hour, the day's review is due; a day the computer was off is caught up
the next time it runs, from where the last review left off, so nothing new is skipped. A review its supervisor did not
judge (no answer, an answer cut at the output limit, no quota or budget) leaves nothing read: the next one reads from
the last completed checkpoint, without dropping old pending memories. Partial reviews keep their progress in the
journal until the remaining memories are judged. Between reviews, enough new
memories wake the observer for a pass of its own, which the supervisor then reads with the rest.

With night_hours set (say 4 to 8), no model is called outside them: the review runs at the first tick inside, and
for the rest of those hours the supervisor studies older memories, a batch at a time, oldest first and going on each
night from where it stopped (study). It closes the night with a reflection of its own. No call outlasts the hours.

A review:
1. reads from INFINITO what is new since the last review (inventory), the engine's latest reflections with the
   person's comments on them, and the task queue;
2. the observer marks what matters; the investigator turns it into falsifiable hypotheses, each with a check that
   the engine runs as a read-only recall; the baseline makes one cheap pass of its own, kept blind;
3. the supervisor reads all of it, the whole inventory included, audits its children, judges the hypotheses against
   the checks, writes its reflection and proposes guidelines. When its input limit cannot hold everything, the day
   comes first: the task queue and then its own earlier reflections give way, the oldest first (_budget);
4. the referee (validate.py) sets aside every claim that cites something it was not shown;
5. the reflection goes to INFINITO's reflections (only in a live run); the proposals wait for the person;
6. a report for the person, and the diary, record all of it, costs included.
Without the person's authorization to spend (python -m cognition authorize), a review is a dry run: no model is
called (stand-ins answer), nothing is written to INFINITO, nothing is spent.
"""
import json
import os
import random
import re
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import profiles, roles, validate
from .diary import Diary, approved_guidelines, proposals
from .infinito import InfinitoError
from .ledger import Ledger, UnknownPrice, cost_eur, estimate_eur
from .providers import TIMEOUT, Fake, ProviderError

LOCK_STALE_SECONDS = 3 * 3600
SUPERVISOR_EXTRA = 40000  # characters the children's reports, the checks and the instructions may add
REFLECTIONS_DAYS = 21
# However long the day, the newest reflections and the person's comments on them (how the person supervises the
# supervisor) keep this much room; the rest of the reflections give way before the day does.
REFLECTIONS_RESERVE = 8000
CLOSE_RETRY_SECONDS = 10 * 60  # a failed night close is tried again only with this much of the night left
CHECK_LIMIT = 8
NEW_HEADER = re.compile(r"Memories saved [^\n]*?\((\d+)\)")
EARLIER = "\nYour latest earlier reflections"
HOW_TO_REFLECT = "\nHow to write a reflection"
KEPT_AS = re.compile(r"Kept as your reflection ([0-9a-f]{8})")
REFLECTION_START = re.compile(r"^\[[0-9a-f]{8}\] \(")
CUT_MARK = "[... cortado por el límite de entrada]"


class Busy(Exception):
    pass


class ConfigChanged(Busy):
    """The runner was constructed before a configuration change; start again."""
    pass


class Stopped(Exception):
    """The person paused the engine, revoked its authorization or changed its settings while a run was going on: it
    stops before its next call to a model, as an interrupted run does, and the next run starts that review again."""
    pass


# Written by «deauthorize» when a run held the lock: the diary takes one writer at a time, so the next run that holds
# the lock records the revocation there, with the time it was made.
REVOKED = "REVOKED"


def _cut_lines(text: str, room: int) -> str:
    """The text in room characters, cut at a line so no line is split, and saying it was cut."""
    if len(text) <= room:
        return text
    # A prefix without a newline is not a complete first line, even if it contains a memory ID.
    boundary = text.rfind("\n", 0, max(0, room - len(CUT_MARK)) + 1)
    return (text[:boundary] + "\n" if boundary >= 0 else "") + CUT_MARK


def _reflection_entries(text: str) -> Tuple[List[str], List[str]]:
    """A listing of reflections split into its head (the lines before the first one) and one block per reflection, in
    the order listed (oldest first), each with the indented lines that follow it."""
    head, entries = [], []
    for line in (text or "").splitlines():
        if REFLECTION_START.match(line):
            entries.append([line])
        elif entries:
            entries[-1].append(line)
        else:
            head.append(line)
    return head, ["\n".join(entry) for entry in entries]


def _latest_reflections(text: str, room: int) -> str:
    """The most recent reflections that fit in room, the oldest giving way first, with a line saying how many were
    left out. If not even the newest fits, it is cut at a line."""
    head, entries = _reflection_entries(text)
    if not entries:
        return _cut_lines(text, room)
    for start in range(len(entries) + 1):
        note = [f"[... {start} reflexiones anteriores no caben en la entrada]"] if start else []
        candidate = "\n".join(head + note + entries[start:])
        if len(candidate) <= room:
            return candidate
    return _cut_lines("\n".join(head + entries[-1:]), room)


def _read(ids: List[str], text: str) -> int:
    """How many of these memories are in the text whole: a cut never splits a line, so an id shown is a line shown."""
    starts = {m[0] for line in text.splitlines() if (m := validate.memory_ids(line.strip()))
              and line.strip().startswith(f"[{m[0]}]")}
    return sum(1 for i in ids if i in starts)


def _utc(moment: datetime) -> str:
    """How INFINITO's reflection_context reads a time: ISO, naive, in UTC."""
    return moment.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def _parse_at(at: str) -> datetime:
    return datetime.fromisoformat(at)


class Engine:
    def __init__(self, folder: Path, config: dict, infinito, make_model: Callable, *, live: bool,
                 clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
                 check_config: Optional[Callable[[], bool]] = None):
        config = profiles.configure(config)
        self.folder, self.config, self.infinito, self.make_model = folder, config, infinito, make_model
        self.live, self.clock = live, clock
        self.check_config = check_config
        self.diary = Diary(folder, clock=lambda: self.clock().astimezone(timezone.utc).isoformat(timespec="seconds"))
        self.ledger = Ledger(folder, config)
        folder.mkdir(parents=True, exist_ok=True)

    # State

    def paused(self) -> bool:
        return (self.folder / "PAUSED").exists()

    @contextmanager
    def lock(self):
        path = self.folder / "run.lock"
        try:
            if time.time() - path.stat().st_mtime > LOCK_STALE_SECONDS:
                path.unlink()
        except FileNotFoundError:
            pass
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise Busy() from None
        try:
            os.write(handle, str(os.getpid()).encode())
            os.close(handle)
            if self.check_config is not None and not self.check_config():
                raise ConfigChanged()
            # Another process may have charged the ledger before this lock was acquired.
            self.ledger = Ledger(self.folder, self.config)
            self._record_revocation()
            yield
        finally:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def _record_revocation(self) -> None:
        path = self.folder / REVOKED
        try:
            at = path.read_text(encoding="utf-8").strip() or None
        except FileNotFoundError:
            return
        self.diary.append("spend_authorization", granted=False, at=at, recorded_late=True)
        path.unlink(missing_ok=True)

    def stop_reason(self) -> Optional[str]:
        """Why a live run must not call a model now: the person's pause, or settings that changed since it began
        (a revoked authorization among them). None when it may go on."""
        if self.paused():
            return "paused"
        if self.check_config is not None and not self.check_config():
            return "settings changed"
        return None

    def last_review(self) -> Optional[dict]:
        """The last review of this mode: a dry run never moves where a live review starts reading from."""
        return self.diary.last("review_end", live=self.live)

    def _judged(self, end: dict) -> bool:
        """Whether the supervisor judged a review. A review_end from before the judged field counts as unjudged when
        its supervisor_review says it did not understand; one with nothing new had nothing to judge."""
        if "judged" in end:
            return bool(end["judged"])
        review = self.diary.last("supervisor_review", run=end.get("run"))
        return not (review and review.get("understood") is False)

    def last_judged_review(self) -> Optional[dict]:
        """The last review of this mode whose supervisor answered."""
        found = None
        for end in self.diary.entries("review_end"):
            if end.get("live") == self.live and self._judged(end):
                found = end
        return found

    def last_completed_review(self) -> Optional[dict]:
        """The last checkpoint, not merely the last supervisor reply. Older journal entries keep their legacy meaning."""
        found = None
        for end in self.diary.entries("review_end"):
            if end.get("live") == self.live and (end["complete"] if "complete" in end else self._judged(end)):
                found = end
        return found

    def _backlog_progress(self) -> set:
        """IDs actually read whole and judged since the last completed checkpoint, in this mode only."""
        completed = self.last_completed_review()
        after = completed["seq"] if completed else 0
        return {memory_id for end in self.diary.entries("review_end")
                if end["seq"] > after and end.get("live") == self.live
                and end.get("judged") and end.get("complete") is False
                for memory_id in end.get("ids", [])}

    def supervisor_problem(self, run: str) -> Optional[str]:
        """Why the supervisor of a run left it unjudged, in a few words for the person; None if it judged it."""
        end = self.diary.last("review_end", run=run)
        if end is None or self._judged(end):
            return None
        error = next((e for e in reversed(list(self.diary.entries("error")))
                      if e.get("run") == run and e.get("role") == "supervisor" and not e.get("task")), None)
        if error:
            return error["code"] + (f" {error['detail']}" if error.get("detail") else "")
        if self.diary.last("budget_skip", run=run, role="supervisor"):
            return "no le quedaba presupuesto"
        call = self.diary.last("call", run=run, role="supervisor")
        if call and not call.get("finished", True):
            return "su respuesta se cortó en el tope de salida, razonamiento incluido"
        return "no dio una respuesta utilizable"

    def _observation_sets(self, since: datetime) -> List[dict]:
        return [self.diary.body(e) or {} for e in self.diary.entries("observation_set")
                if e.get("live") == self.live and e.get("pass_") == "threshold" and _parse_at(e["at"]) > since]

    def night_end(self, now: datetime) -> Optional[datetime]:
        """When tonight's hours end, if night_hours are set and now is inside them; else None."""
        hours = self.config.get("night_hours")
        if not hours or not int(hours[0]) <= now.hour < int(hours[1]):
            return None
        return now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(hours=int(hours[1]))

    def review_due(self, now: datetime) -> bool:
        last = self.last_review()
        if self.config.get("night_hours"):  # once a night, inside the hours; a missed day waits for them too
            return self.night_end(now) is not None and (
                not last or _parse_at(last["at"]).astimezone(now.tzinfo).date() < now.date())
        if not last:
            return True
        last_day = _parse_at(last["at"]).astimezone(now.tzinfo).date()
        if last_day >= now.date():
            return False
        if last_day < now.date() - timedelta(days=1):
            return True  # a day was missed: catch up now
        return now.hour >= int(self.config["review_hour"])

    def tick(self) -> str:
        if self.paused():
            return "paused"
        try:
            with self.lock():
                now = self.clock()
                if self.live:
                    self.sync()
                    self.publish_unreported()
                if not self.config.get("night_hours"):
                    if self.review_due(now):
                        return self.review()
                    if (self.config.get("execution_profile") or {}).get("frequency") == "daily":
                        return "nothing due: daily review profile"
                    return self.watch()
                if self.night_end(now) is None:
                    return "outside the night hours: no model is called"
                said = [self.review()] if self.review_due(now) else []
                end = self.night_end(self.clock())
                if end is not None:
                    said.append(self.study(end))
                return "; ".join(said)
        except Stopped as stop:
            return f"stopped before a model call: {stop}"
        except ConfigChanged:
            return "configuration changed before execution: retry on next tick"
        except Busy:
            return "another run is in progress"

    # The person's word, given on their memory page

    def sync(self) -> int:
        """Bring in what the person decided on their page about each guideline. Their latest word wins."""
        try:
            found = json.loads(self.infinito.call("cognition_decisions"))
        except (InfinitoError, ValueError):
            return 0  # the server is not there yet, or does not have the tool: nothing decided there
        local = {p["id"]: p["status"] for p in proposals(self.diary)}
        changed = 0
        for decided in found if isinstance(found, list) else []:
            pid, status = decided.get("id"), decided.get("status")
            if pid in local and status in ("approved", "rejected", "revoked") and local[pid] != status:
                self.diary.append("policy_decision", proposal=pid, decision=status, actor="owner (web)",
                                  decided_at=decided.get("decided_at"), body={"why": str(decided.get("note") or "")})
                changed += 1
        return changed

    def payload(self, run: str) -> Optional[dict]:
        """A live review as the person's page shows it: built from the diary, so it can be sent again if it failed."""
        entries = [e for e in self.diary.entries() if e.get("run") == run]
        end = next((e for e in entries if e["type"] == "review_end" and e.get("outcome") == "reviewed"), None)
        if end is None:
            return None
        of = lambda kind, **match: next((e for e in entries if e["type"] == kind  # noqa: E731
                                         and all(e.get(k) == v for k, v in match.items())), None)
        review = self.diary.body(of("supervisor_review") or {"seq": 0}) or {}
        hypotheses = (self.diary.body(of("hypothesis_set", arm="hierarchy") or {"seq": 0}) or {}).get("hypotheses", [])
        verdicts = {v.get("hypothesis"): v for v in review.get("verdicts", [])}
        published = of("reflection_published")
        reflection, reflection_id = (self.diary.body(published) or {}) if published else {}, end.get("reflection")
        for again in self.diary.entries("reflection_republished"):  # republished after its source was forgotten
            if reflection_id and again.get("replaces") == reflection_id:
                reflection, reflection_id = self.diary.body(again) or {}, again.get("reflection")
        inventory = of("inventory") or {}
        supervisor = of("call", role="supervisor") or {}
        cover = end.get("coverage") or {}
        return {
            "run": run, "summary": review.get("summary_for_owner", ""),
            "reflection": {"id": reflection_id or "", "text": reflection.get("reflection", ""),
                           "advice": reflection.get("advice") or "", "questions": reflection.get("questions") or [],
                           "sources": reflection.get("sources") or [], "model": supervisor.get("model", "")},
            # What the supervisor had in front of it whole, when the review counted it (from 23/11/2026 on).
            "coverage": {"read": (cover.get("read_by") or {}).get("supervisor", cover.get("inventory", 0)),
                         "reported": inventory.get("reported_new", 0),
                         "nobody": len(cover.get("cited_by_nobody", [])), "limits": cover.get("limits", [])},
            "audit": review.get("audit", []),
            "hypotheses": [{"id": h.get("id"), "statement": h.get("statement"), "falsifier": h.get("falsifier"),
                            "verdict": verdicts.get(h.get("id"), {}).get("verdict", "untested"),
                            "why": verdicts.get(h.get("id"), {}).get("why", ""),
                            "ids": verdicts.get(h.get("id"), {}).get("ids") or h.get("evidence_ids", [])}
                           for h in hypotheses],
            "costs": {"spent_eur": end.get("spent_eur", 0), "cap_eur": end.get("cap_eur", 0)},
            "proposals": [{"id": e["proposal"], "target_role": e["target_role"], **(self.diary.body(e) or {})}
                          for e in entries if e["type"] == "policy_proposal"],
        }

    def publish(self, run: str) -> Optional[str]:
        """Send a live review to the person's page and tell them it is there. None when it could not go."""
        review = self.payload(run)
        if review is None:
            return None
        for proposal in review["proposals"]:
            proposal.pop("salt", None)
        try:
            answer = self.infinito.call("cognition_report", review=review)
        except InfinitoError as error:
            self.diary.append("error", run=run, where="report", code=str(error)[:200])
            return None
        if not answer.startswith(("Kept as review", "Already kept")):
            self.diary.append("error", run=run, where="report", code=answer[:200])
            return None
        self.diary.append("review_reported", run=run, proposals=[p["id"] for p in review["proposals"]])
        if self.config.get("notify", True):
            from .notify import review_waiting

            review_waiting(self.config["server"], len(review["proposals"]), bool(review["reflection"]["text"]),
                           problem=self.supervisor_problem(run))
        return answer

    def publish_unreported(self) -> int:
        """Live reviews of the last week that never reached the person's page (the server was down or older): again."""
        reported = {e.get("run") for e in self.diary.entries("review_reported")}
        week_ago = self.clock() - timedelta(days=7)
        sent = 0
        for end in self.diary.entries("review_end"):
            if (end.get("live") and end.get("outcome") == "reviewed" and end.get("run") not in reported
                    and _parse_at(end["at"]) > week_ago and self.publish(end["run"])):
                sent += 1
        return sent

    # Reading INFINITO

    def _since(self, now: datetime) -> datetime:
        """Never move an unfinished checkpoint forward because time passed, even after a long pause or a crash."""
        completed = self.last_completed_review()
        if completed:
            return _parse_at(completed.get("checkpoint", completed["at"]))
        first = next((e for e in self.diary.entries("review_start") if e.get("live") == self.live), None)
        return _parse_at(first["since"]) if first and first.get("since") else now - timedelta(days=1)

    def inventory(self, since: datetime, now: datetime) -> dict:
        context = self.infinito.call("reflection_context", since=_utc(since))
        new_part, _, earlier_part = context.partition(EARLIER)
        reported = int(NEW_HEADER.search(new_part).group(1)) if NEW_HEADER.search(new_part) else 0
        ids = validate.memory_ids(new_part)
        listing = self.infinito.call("list_memories")
        whole = {}
        for line in listing.splitlines():
            found = validate.memory_ids(line)
            if found:
                whole.setdefault(found[0], line.strip())
        missing = reported - len(ids)
        if missing > 0:
            # INFINITO lists only the latest 30 new ones. The others are the ones saved just before them: in the full
            # listing (by day, then in the order they were saved), the last ones from that day on that it did not list.
            first_day = since.astimezone(timezone.utc).date().isoformat()
            candidates = [m for m, line in whole.items() if m not in ids
                          and (re.search(r"\] \((\d{4}-\d{2}-\d{2})", line) or [None, ""])[1] >= first_day]
            ids = candidates[-missing:] + ids
        short = {m: line.strip() for line in new_part.splitlines() for m in validate.memory_ids(line)[:1]}
        lines = [whole.get(m) or short.get(m, f"[{m}]") for m in ids]
        listing = self.infinito.call("reflection_list",
                                     since=(now - timedelta(days=REFLECTIONS_DAYS)).date().isoformat())
        # reflection_context repeats the latest reflections, which the listing of the last weeks already has: each goes
        # in once, and any older one it adds goes before them, so that it is the first to give way when room is short.
        head, recent = _reflection_entries(listing)
        listed = {validate.reflection_ids(entry)[0] for entry in recent}
        _, context = _reflection_entries(earlier_part.split(HOW_TO_REFLECT, 1)[0])
        older = [entry for entry in context if validate.reflection_ids(entry)[0] not in listed]
        try:
            tasks = self.infinito.call("task_list")
        except InfinitoError:
            tasks = "(the task queue could not be read)"
        return {"ids": ids, "text": "\n".join(lines), "reported_new": reported, "shown_new": len(ids),
                "source_complete": bool(NEW_HEADER.search(new_part)) and len(set(ids)) == len(ids) == reported
                and all(m in whole for m in ids), "full_ids": [m for m in ids if m in whole],
                "reflections": "\n".join(head + older + recent), "tasks": tasks}

    # Calling a model

    def _fit(self, role: str, text: str, other_chars: int) -> Tuple[str, bool]:
        room = int(self.config["roles"][role]["max_input_chars"]) - other_chars
        return _cut_lines(text, room), len(text) > room

    def _budget(self, role: str, blocks: List[Tuple[str, str, Callable[[str, int], str], int]],
                fixed_chars: int) -> Tuple[Dict[str, str], Dict[str, List[int]]]:
        """Fits a role's input into its limit in order of priority: each block takes what it needs from what the ones
        before it left, so the last ones give way first, each in its own way (cut at a line, or the oldest reflections
        out first). A block's reserve is set aside for it before the others take theirs. The texts as shown, and per
        block [characters shown, characters it had]."""
        room = int(self.config["roles"][role]["max_input_chars"]) - fixed_chars
        room -= sum(min(len(text), reserve) for _, text, _, reserve in blocks)
        shown, sizes = {}, {}
        for name, text, shorten, reserve in blocks:
            room += min(len(text), reserve)  # its own reserve is its to use now
            kept = text if len(text) <= room else shorten(text, max(room, 0))
            shown[name], sizes[name] = kept, [len(kept), len(text)]
            room -= len(kept)
        return shown, sizes

    def supervisor_share(self, inventory: dict) -> float:
        """What the supervisor's call may cost, held back from the children: the review needs it most. Nothing is held
        when it could not be paid for anyway, or its price is unknown."""
        if not self.live:
            return 0.0
        settings = self.config["roles"]["supervisor"]
        chars = (len(inventory["text"]) + len(inventory["reflections"]) + len(inventory["tasks"]) + SUPERVISOR_EXTRA)
        try:
            share = max(estimate_eur(profiles.price_config(self.config, route), route["model"],
                                     min(chars, int(settings["max_input_chars"])), int(settings["max_output"]))
                        for route in profiles.candidates(self.config, "supervisor"))
        except UnknownPrice:
            return 0.0
        remaining = self.ledger.remaining(self.clock().date())
        return share if share <= remaining else 0.0

    def ask(self, run: str, role: str, prompt: str, *, hold: float = 0.0,
            task: Optional[str] = None) -> Optional[dict]:
        """One call to a role's model. task gives that model other instructions than the role's own (the night study:
        the supervisor's model, without the role's guidelines)."""
        if self.live:  # checked before every call, so a pause or a revocation also stops a long night
            why = self.stop_reason()
            if why:
                self.diary.append("run_stopped", run=run, role=role, reason=why)
                raise Stopped(why)
        common = self.config["roles"][role]
        guidelines = approved_guidelines(self.diary, role) if task is None else []
        system = roles.system(task or role, guidelines, self.config.get("missions") or [])
        routes = profiles.candidates(self.config, role) if self.live else [common]
        for index, route in enumerate(routes):
            settings = {**route, "max_output": common["max_output"]}
            day = self.clock().date()
            header = {"run": run, "role": role, "provider": settings.get("provider") if self.live else "fake",
                      "model": settings.get("model") if self.live else "fake", "prompt_version": roles.PROMPT_VERSION,
                      "guidelines": [g["id"] for g in guidelines], "prompt_chars": len(system) + len(prompt),
                      **({"task": task} if task else {})}
            if self.config.get("execution_profile") is not None:
                header["route_index"] = index
                if len(system) + len(prompt) > common["max_input_chars"]:
                    self.diary.append("error", **header, code="profile_input_limit")
                    return None
            try:
                os.utime(self.folder / "run.lock")
            except OSError:
                pass
            end = self.night_end(self.clock())
            if end is not None and self.live:
                left = (end - self.clock()).total_seconds() - 60
                if left <= 0:
                    self.diary.append("error", **header, code="night_over")
                    return None
                settings["timeout"] = min(float(settings.get("timeout") or TIMEOUT), left)
            estimate = 0.0
            price_conf = profiles.price_config(self.config, route)
            if self.live:
                try:
                    estimate = estimate_eur(price_conf, settings["model"], len(system) + len(prompt),
                                            int(settings["max_output"]))
                except UnknownPrice:
                    self.diary.append("error", **header, code="unknown_price")
                    return None
                if estimate + hold > self.ledger.remaining(day):
                    self.diary.append("budget_skip", **header, estimate_eur=round(estimate, 4),
                                      remaining_eur=round(self.ledger.remaining(day), 4), held_eur=round(hold, 4))
                    continue  # a cheaper explicitly configured route may still fit
            try:
                model = self.make_model(role, settings) if self.live else Fake(role)
                reply = model.complete(system, prompt, int(settings["max_output"]))
            except ProviderError as error:
                self._failed(header, error)
                if profiles.retryable(error):
                    continue
                return None
            cost = cost_eur(price_conf, settings["model"], reply.usage.as_dict()) if self.live else 0.0
            if self.live:
                self.ledger.charge(day, cost, overrun=(cost - estimate) if cost > estimate else None)
            data = roles.parse(reply.text) if reply.finished else None
            self.diary.append("call", **header, usage=reply.usage.as_dict(), cost_eur=round(cost, 5),
                              finished=reply.finished, understood=data is not None)
            # Do not repeat a potentially billable successful-but-unusable response.
            return data
        return None

    def _failed(self, header: dict, error: ProviderError) -> None:
        detail = getattr(error, "detail", None)
        self.diary.append("error", **header, code=str(error), **({"detail": detail} if detail else {}))

    # Between reviews

    def watch(self) -> str:
        now = self.clock()
        last = self.diary.last("observation_set", live=self.live)
        since = max([self._since(now)] + ([_parse_at(last["at"])] if last else []))
        try:
            context = self.infinito.call("reflection_context", since=_utc(since))
        except InfinitoError as error:
            return f"INFINITO did not answer: {error}"
        match = NEW_HEADER.search(context)
        new = int(match.group(1)) if match else 0
        if new < int(self.config["observer_threshold"]):
            return f"nothing due ({new} new memories)"
        run = f"w{now:%Y%m%d%H%M}"
        inventory = self.inventory(since, now)
        text, cut = self._fit("observer", inventory["text"], 4000)
        data = self.ask(run, "observer", roles.section("Recuerdos nuevos", text))
        kept, aside = validate.grounded(roles.items(data, "observations"), "memory_ids", set(inventory["ids"]))
        self.diary.append("observation_set", run=run, ids=inventory["ids"], pass_="threshold", truncated=cut,
                          live=self.live, body={"observations": kept, "set_aside": aside})
        return f"observer pass on {len(inventory['ids'])} new memories"

    # The night study

    def _study_batch(self, lines: Dict[str, str]) -> Tuple[int, List[str]]:
        """The next memories to study, oldest first, from where the last pass stopped; a new round once all are done."""
        passes = [e for e in self.diary.entries("study_pass") if e.get("live") == self.live]
        round_ = max([int(e.get("round", 1)) for e in passes] or [1])
        done = {i for e in passes if int(e.get("round", 1)) == round_ for i in e.get("ids", [])}
        left = [i for i in lines if i not in done]
        if not left:
            round_, left = round_ + 1, list(lines)
        batch, size = [], 0
        for memory in left:
            size += len(lines[memory]) + 1
            if batch and size > int(self.config["study_batch_chars"]):
                break
            batch.append(memory)
        return round_, batch

    def study(self, end: datetime) -> str:
        """Until the night hours end: the supervisor's model reads older memories a batch at a time and notes what it
        finds, each finding resting on memories of that batch; then one reflection on the night. Live runs only."""
        if not self.live:
            return "night study: only when authorized"
        night = f"n{end:%Y%m%d}"
        if self.diary.last("study_end", run=night):
            return "night study: done for tonight"
        try:
            listing = self.infinito.call("list_memories")
        except InfinitoError as error:
            return f"night study: INFINITO did not answer: {error}"
        lines = {}
        for line in listing.splitlines():
            found = validate.memory_ids(line)
            if found:
                lines.setdefault(found[0], line.strip())
        if not lines:
            return "night study: no memories"
        room = int(self.config["study_pass_minutes"]) + int(self.config["study_close_minutes"])
        made = failed = 0
        rounds = self.config.get("study_rounds_per_night")
        most = int(float(rounds) * len(lines)) if rounds else None  # memories a night may read, e.g. once each
        read = sum(len(e.get("ids", [])) for e in self.diary.entries("study_pass") if e.get("run") == night)
        while failed < 2 and (end - self.clock()).total_seconds() >= room * 60:
            if most is not None and read >= most:
                break
            round_, batch = self._study_batch(lines)
            text, cut = self._fit("supervisor", "\n".join(lines[i] for i in batch), 6000)
            shown = [i for i in batch if f"[{i}]" in text]
            data = self.ask(night, "supervisor", roles.section(f"Recuerdos a repasar ({len(shown)})", text),
                            task="study")
            if data is None:
                failed += 1
                continue
            failed = 0
            findings, aside = validate.grounded(roles.items(data, "findings"), "memory_ids", set(shown))
            self.diary.append("study_pass", run=night, round=round_, ids=shown, live=self.live, truncated=cut,
                              body={"findings": findings, "set_aside": aside})
            made += 1
            read += len(shown)
        return self._study_close(night, end, validate.open_ids(listing), made)

    def _study_close(self, night: str, end: datetime, still_open: set, made: int) -> str:
        passes = [e for e in self.diary.entries("study_pass") if e.get("run") == night]
        findings = [f for e in passes for f in (self.diary.body(e) or {}).get("findings", [])]
        if (end - self.clock()).total_seconds() < 120:
            return f"night study: {made} passes, the hours ended before closing"
        reflection, dropped, published, summary = {}, [], None, ""
        if findings:
            try:
                earlier = self.infinito.call(
                    "reflection_list", since=(self.clock() - timedelta(days=REFLECTIONS_DAYS)).date().isoformat())
            except InfinitoError:
                earlier = ""
            # One finding per line: compact, and a cut never splits one.
            report = "\n".join(json.dumps(f, ensure_ascii=False) for f in findings)
            closed, shown = None, {"findings": report, "reflections": earlier}
            for share in (1, 2):  # a failed close is tried once more on half the findings, while there is time
                if share > 1 and (closed is not None or (end - self.clock()).total_seconds() < CLOSE_RETRY_SECONDS):
                    break
                cap = int(self.config["study_close_chars"]) // share
                text = report if len(report) <= cap else (
                    report[:cap].rsplit("\n", 1)[0] + "\n[... cortado: más hallazgos de los que caben]")
                # The night's findings first: its earlier reflections take what is left, the oldest giving way first.
                shown, sizes = self._budget("supervisor", [("findings", text, _cut_lines, 0),
                                                           ("reflections", earlier, _latest_reflections,
                                                            REFLECTIONS_RESERVE)], 6000)
                self.diary.append("input_budget", run=night, role="supervisor", task="study_close", blocks=sizes)
                closed = self.ask(night, "supervisor", roles.section("Hallazgos de esta noche", shown["findings"])
                                  + roles.section("Tus reflexiones recientes y los comentarios de la persona",
                                                  shown["reflections"]), task="study_close")
            cited = {i for f in findings for i in f.get("memory_ids", []) if i in shown["findings"]}
            reflection, dropped = validate.reflection((closed or {}).get("reflection"), cited,
                                                      set(validate.reflection_ids(shown["reflections"])),
                                                      avoid=still_open)
            summary = str((closed or {}).get("summary_for_owner") or "")[:1500]
            if reflection:
                try:
                    answer = self.infinito.call("reflection_add",
                                                model=self.diary.last("call", run=night, role="supervisor", task="study_close")["model"], **reflection)
                    kept_as = KEPT_AS.search(answer)
                    published = kept_as.group(1) if kept_as else None
                    self.diary.append("reflection_published" if published else "reflection_refused", run=night,
                                      ids=reflection["sources"], reflection=published,
                                      body={**reflection, "server": answer[:500], "dropped": dropped})
                except InfinitoError as error:
                    self.diary.append("reflection_refused", run=night, ids=reflection["sources"],
                                      body={**reflection, "server": str(error)[:500], "dropped": dropped})
        studied = sorted({i for e in passes for i in e.get("ids", [])})
        self.diary.append("study_end", run=night, passes=len(passes), studied=len(studied), findings=len(findings),
                          reflection=published, live=self.live, body={"summary_for_owner": summary})
        folder = self.folder / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{end:%Y-%m-%d}-noche.md"
        out = [f"# Motor cognitivo · repaso nocturno del {end:%d/%m/%Y}", "",
               f"Ejecución {night} · {len(passes)} tandas · {len(studied)} recuerdos repasados · "
               f"{len(findings)} hallazgos. Un hallazgo es la lectura del supervisor, no un hecho.", ""]
        if summary:
            out += ["## Lo que te dice", "", summary, ""]
        if reflection:
            out += ["## Su reflexión de la noche", "", reflection["reflection"], ""]
            if reflection.get("advice"):
                out += [f"*Consejo que se da:* {reflection['advice']}", ""]
            out += [f"- {q}" for q in reflection.get("questions") or []] + [""]
            out += ["Publicada en INFINITO como reflexión " + published + ": la ves en Reflexiones." if published
                    else "No se pudo publicar en INFINITO.", ""]
        out += ["## Hallazgos", ""]
        out += [f"- **{f.get('kind', '')}** · {f.get('note', '')} ({', '.join(f.get('memory_ids', []))})"
                for f in findings] or ["Ninguno."]
        errors = [e for e in self.diary.entries("error") if e.get("run") == night]
        if errors:  # a night that stopped early says why, not only that it found nothing
            out += ["", "## Errores", ""] + [f"- {e.get('task') or e.get('role')}: error {e['code']}"
                                             + (f" ({e['detail']})" if e.get("detail") else "") for e in errors]
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        return f"night study {night}: {len(passes)} passes, {len(findings)} findings; report in {path}"

    # The review

    def review(self) -> str:
        now = self.clock()
        run = f"r{now:%Y%m%d%H%M}"
        since = self._since(now)
        self.diary.append("review_start", run=run, live=self.live, since=since.isoformat())
        try:
            inventory = self.inventory(since, now)
        except InfinitoError as error:
            self.diary.append("error", run=run, where="inventory", code=str(error)[:200])
            return f"INFINITO did not answer: {error}"
        # A partial review may have judged some IDs already. Do not spend again on those while catching up.
        done = self._backlog_progress()
        remaining = [(m, line) for m, line in zip(inventory["ids"], inventory["text"].split("\n")) if m not in done]
        skipped = len(inventory["ids"]) - len(remaining)
        inventory["ids"] = [m for m, _ in remaining]
        inventory["text"] = "\n".join(line for _, line in remaining)
        inventory["shown_new"] = len(remaining)
        inventory["reported_new"] = max(0, inventory["reported_new"] - skipped)
        known = set(inventory["ids"])
        still_open = validate.open_ids(inventory["text"])
        self.diary.append("inventory", run=run, ids=inventory["ids"], reported_new=inventory["reported_new"],
                          shown_new=inventory["shown_new"])
        if not inventory["ids"]:
            if not inventory["source_complete"]:
                self.diary.append("review_end", run=run, outcome="inventory incomplete", live=self.live,
                                  judged=False, complete=False)
                return "INFINITO inventory incomplete: checkpoint retained; will retry the missing memories"
            self.diary.append("review_end", run=run, outcome="nothing new", live=self.live,
                              complete=True, checkpoint=now.isoformat(timespec="seconds"))
            return self._report(run, now, inventory, {}, nothing_new=True)

        cut, read = {}, {}
        hold = self.supervisor_share(inventory)
        earlier = self._observation_sets(since)
        # Observer
        text, cut["observer"] = self._fit("observer", inventory["text"], 4000)
        read["observer"] = _read(inventory["ids"], text)
        observed = self.ask(run, "observer", roles.section("Recuerdos nuevos desde la última revisión", text),
                            hold=hold)
        observations, observations_aside = validate.grounded(roles.items(observed, "observations"), "memory_ids",
                                                             known)
        for body in earlier:
            observations += body.get("observations", [])
        self.diary.append("observation_set", run=run, ids=[i for o in observations for i in o.get("memory_ids", [])],
                          pass_="review", live=self.live,
                          body={"observations": observations, "set_aside": observations_aside})

        # Investigator
        report = json.dumps({"observations": observations}, ensure_ascii=False, indent=1)
        text, cut["investigator"] = self._fit("investigator", inventory["text"], len(report) + 4000)
        read["investigator"] = _read(inventory["ids"], text)
        investigated = self.ask(run, "investigator", roles.section("Recuerdos nuevos", text)
                                + roles.section("Informe del observador", report), hold=hold)
        observed_ids = {str(o["id"]) for o in observations if o.get("id")}
        hypotheses, hypotheses_aside = validate.hypotheses(roles.items(investigated, "hypotheses"), known,
                                                           observed_ids)
        self.diary.append("hypothesis_set", run=run, arm="hierarchy",
                          ids=[i for h in hypotheses for i in h.get("evidence_ids", [])],
                          body={"hypotheses": hypotheses, "set_aside": hypotheses_aside})

        # Checks: read-only recalls the investigator asked for, to put each hypothesis to the test
        checks, check_ids = [], set()
        for hypothesis in hypotheses[:int(self.config["max_checks"])]:
            query = str(hypothesis.get("check_query") or "").strip()[:300]
            if not query:
                continue
            try:
                answer = self.infinito.call("recall", query=query, limit=CHECK_LIMIT)
            except InfinitoError as error:
                checks.append({"hypothesis": hypothesis.get("id"), "query": query, "error": str(error)[:200]})
                continue
            lines = [line.strip() for line in answer.splitlines() if validate.memory_ids(line)]
            found = [validate.memory_ids(line)[0] for line in lines]
            check_ids.update(found)
            still_open |= validate.open_ids(answer)
            checks.append({"hypothesis": hypothesis.get("id"), "query": query, "found_ids": found, "lines": lines})
        self.diary.append("check_set", run=run, ids=sorted(check_ids),
                          body={"checks": [{k: v for k, v in c.items() if k != "lines"} for c in checks]})

        # Baseline: one cheap pass over the same inventory, for the blind comparison
        text, cut["baseline"] = self._fit("baseline", inventory["text"], 2000)
        read["baseline"] = _read(inventory["ids"], text)
        baseline = self.ask(run, "baseline", roles.section("Recuerdos nuevos", text), hold=hold)
        # The baseline never sees the observer's report: an observation it cites is one it was not shown.
        baseline_hypotheses, baseline_aside = validate.hypotheses(roles.items(baseline, "hypotheses"), known, set())
        self.diary.append("hypothesis_set", run=run, arm="baseline",
                          ids=[i for h in baseline_hypotheses for i in h.get("evidence_ids", [])],
                          body={"hypotheses": baseline_hypotheses, "set_aside": baseline_aside})

        # Supervisor
        pending = [p for p in proposals(self.diary) if p["status"] == "pending"]
        reports = (roles.section("Informe del observador (lo apartado por el árbitro va aparte)",
                                 json.dumps({"observations": observations, "set_aside": observations_aside},
                                            ensure_ascii=False, indent=1))
                   + roles.section("Hipótesis del investigador",
                                   json.dumps({"hypotheses": hypotheses, "set_aside": hypotheses_aside},
                                              ensure_ascii=False, indent=1))
                   + roles.section("Pruebas buscadas en la memoria para cada hipótesis",
                                   "\n".join(f"{c['hypothesis']} · consulta «{c['query']}»:\n  "
                                             + "\n  ".join(c.get("lines") or [c.get("error", "nada encontrado")])
                                             for c in checks)))
        waiting = roles.section("Pautas que ya propusiste y esperan a la persona (no las repitas)",
                                "\n".join(f"[{p['id']}] {p['target_role']}: {p['guideline']}" for p in pending))
        # The day first: it is the evidence the supervisor is there to judge. The task queue and then its own earlier
        # reflections take what is left, the oldest giving way first, past a reserve for the newest. Fitting the day
        # into what they left, as before, let it read 18 of 92 memories on 21/11/2026 and 0 of 5 on 23/11/2026.
        shown, sizes = self._budget("supervisor", [("inventory", inventory["text"], _cut_lines, 0),
                                                   ("tasks", inventory["tasks"], _cut_lines, 0),
                                                   ("reflections", inventory["reflections"], _latest_reflections,
                                                    REFLECTIONS_RESERVE)],
                                    len(reports) + len(waiting) + 6000)
        whole = len(inventory["ids"])
        read["supervisor"] = _read(inventory["ids"], shown["inventory"])
        cut["supervisor"] = sizes["inventory"][0] < sizes["inventory"][1]
        self.diary.append("input_budget", run=run, role="supervisor", blocks=sizes, read=read["supervisor"], of=whole)
        title = (f"Inventario íntegro del día ({whole} recuerdos)" if not cut["supervisor"]
                 else f"Inventario del día, cortado: caben enteros {read['supervisor']} de {whole} recuerdos")
        prompt = (roles.section(title, shown["inventory"]) + reports
                  + roles.section("Tus reflexiones recientes y los comentarios de la persona sobre ellas",
                                  shown["reflections"])
                  + waiting + roles.section("Cola de tareas", shown["tasks"]))
        judged = self.ask(run, "supervisor", prompt)
        # What it may cite: the day's memories and the checks' finds that its input actually held (a memory cut out of
        # it, and named nowhere else, is one it never saw).
        evidence = {i for i in known | check_ids if i in prompt}
        audit, audit_aside = validate.grounded(roles.items(judged, "audit"), "ids", evidence)
        named = {h.get("id") for h in hypotheses}
        verdicts, verdicts_aside = validate.grounded(
            [v for v in roles.items(judged, "verdicts") if v.get("hypothesis") in named], "ids", evidence)
        reflection, dropped = validate.reflection((judged or {}).get("reflection"), evidence,
                                                  set(validate.reflection_ids(shown["reflections"])),
                                                  avoid=still_open)
        self.diary.append("supervisor_review", run=run, ids=sorted(set(i for a in audit for i in a["ids"])
                                                                   | set(i for v in verdicts for i in v["ids"])),
                          understood=judged is not None,
                          body={"audit": audit, "verdicts": verdicts,
                                "set_aside": audit_aside + verdicts_aside,
                                "summary_for_owner": str((judged or {}).get("summary_for_owner") or "")[:1500]})

        # The reflection: the person reads it, comments on it, hides or deletes it on their memory page
        published = None
        if reflection and self.live:
            try:
                answer = self.infinito.call("reflection_add", model=self.diary.last("call", run=run, role="supervisor")["model"],
                                            **reflection)
                kept_as = KEPT_AS.search(answer)
                published = kept_as.group(1) if kept_as else None
                self.diary.append("reflection_published" if published else "reflection_refused", run=run,
                                  ids=reflection["sources"], reflection=published,
                                  body={**reflection, "server": answer[:500], "dropped": dropped})
            except InfinitoError as error:
                self.diary.append("reflection_refused", run=run, ids=reflection["sources"],
                                  body={**reflection, "server": str(error)[:500], "dropped": dropped})
        elif reflection:
            self.diary.append("reflection_not_published", run=run, ids=reflection["sources"], reason="dry run",
                              body={**reflection, "dropped": dropped})
        else:
            self.diary.append("reflection_not_published", run=run, reason="none kept", body={"dropped": dropped})

        # Proposals: they wait for the person
        made = []
        for number, proposal in enumerate(roles.items(judged, "proposals"), 1):
            target = proposal.get("target_role")
            guideline = str(proposal.get("guideline") or "").strip()[:600]
            if target not in ("observer", "investigator", "supervisor") or not guideline:
                continue
            pid = f"P{run[1:]}-{number}"  # unique per run: two reviews of one day never share an id
            self.diary.append("policy_proposal", run=run, proposal=pid, target_role=target,
                              body={"guideline": guideline, "rationale": str(proposal.get("rationale") or "")[:600],
                                    "test": str(proposal.get("test") or "")[:400]})
            made.append(pid)

        cover = validate.coverage(inventory["ids"], {
            "observer": [i for o in observations for i in o.get("memory_ids", [])],
            "investigator": [i for h in hypotheses for i in h.get("evidence_ids", [])],
            "supervisor": [i for a in audit for i in a["ids"]] + [i for v in verdicts for i in v["ids"]]
                          + (reflection.get("sources", []) if reflection else [])},
            reported_new=inventory["reported_new"], shown_new=inventory["shown_new"], truncated=cut, read_by=read,
            shortened={name: size for name, size in sizes.items() if name != "inventory" and size[0] < size[1]})
        blind = self._blind(run, now, hypotheses, baseline_hypotheses)
        # A reply is not proof the entire inventory was read. Record only whole source lines actually shown.
        shown_lines = set(shown["inventory"].splitlines())
        full = set(inventory["full_ids"])
        reviewed_ids = [m for m, line in remaining if m in full and line in shown_lines] if judged is not None else []
        complete = inventory["source_complete"] and judged is not None and len(reviewed_ids) == len(remaining)
        # Use the start of the read, not the end of model work: memories arriving during inference remain eligible.
        self.diary.append("review_end", run=run, outcome="reviewed", judged=judged is not None, live=self.live,
                          complete=complete, ids=reviewed_ids, checkpoint=now.isoformat(timespec="seconds") if complete else None,
                          coverage=cover, proposals=made, reflection=published,
                          spent_eur=round(self.ledger.spent(now.date()), 4), cap_eur=self.ledger.cap(now.date()))
        problem = self.supervisor_problem(run)
        if self.live:  # to the person's page, where they read it all and decide on the guidelines
            self.publish(run)
        said = self._report(run, now, inventory, {
            "observations": observations, "observations_aside": observations_aside, "hypotheses": hypotheses,
            "hypotheses_aside": hypotheses_aside, "checks": checks, "verdicts": verdicts, "audit": audit,
            "aside": audit_aside + verdicts_aside + baseline_aside, "reflection": reflection, "dropped": dropped,
            "published": published, "proposals": made, "coverage": cover, "blind": blind,
            "summary": str((judged or {}).get("summary_for_owner") or ""), "problem": problem})
        return said + (f"; the supervisor did not judge it ({problem}): the next review reads it again"
                       if problem else ("; incomplete inventory: pending memories retained" if not complete else ""))

    def _blind(self, run: str, now: datetime, hierarchy: List[dict], baseline: List[dict]) -> List[dict]:
        """Both arms' hypotheses under neutral labels, shuffled, for the person to rate without knowing whose is
        whose. Which arm each came from stays in the diary until the comparison."""
        mixed = [("hierarchy", h) for h in hierarchy] + [("baseline", h) for h in baseline]
        random.SystemRandom().shuffle(mixed)
        shown = []
        for number, (arm, hypothesis) in enumerate(mixed, 1):
            label = f"X{run[5:]}-{number}"
            shown.append({"label": label, "statement": hypothesis.get("statement", ""),
                          "falsifier": hypothesis.get("falsifier", "")})
            self.diary.append("blind_item", run=run, label=label, ids=hypothesis.get("evidence_ids", []),
                              body={"arm": arm, "hypothesis": hypothesis.get("id")})
        return shown

    # The person's report

    def _report(self, run: str, now: datetime, inventory: dict, done: dict, *, nothing_new: bool = False) -> str:
        from .report import render

        folder = self.folder / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{now:%Y-%m-%d}.md"
        if path.exists():
            path = folder / f"{now:%Y-%m-%d}-{now:%H%M}.md"
        path.write_text(render(self, run, now, inventory, done, nothing_new=nothing_new), encoding="utf-8")
        return f"review {run} done; report in {path}"
