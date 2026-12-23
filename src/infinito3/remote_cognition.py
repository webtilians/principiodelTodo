"""The cognitive engine's reports, for the person to read in full and decide on, on their memory page.

The engine is one more app connected to the person's memory: INFINITO's own (cognition/ in this repository), or the
assistant the person chose to be it (Dot, since 12/12/2026). Each run leaves one report here with cognition_report,
sealed with the memory's key (cognition.sealed), as the engine wrote it. A report has a kind: the PC engine's daily
review (what was new, what its children made of it, how each hypothesis held up, its reflection, the guidelines it
proposes), the diary of the person's day, the weekly review, or a working cycle. The run is its id: the same run is
never kept twice, so an engine that is not sure a report arrived just sends it again.

What the engine follows from one run to the next (follow_up): each item opens in one report and changes in later ones,
by its id, until it is closed, only with the ids of the memories that show it done, or dropped, only with a note saying
why. An update keeps what it does not say. The latest state of every item is kept apart from the reports (tracked), so
it outlives the last MAX_REVIEWS: open items are never cut, closed and dropped ones are cut to the last MAX_DONE.
cognition_follow_ups gives the engine that state at the start of a run; the page and every app's briefing show what is
open.

The memory page shows a notice on every page while a report is unread or a guideline waits, and every report in full
under «Motor cognitivo». There, and only there, signed in with their password, the person accepts, rejects or
withdraws each guideline. No tool can: cognition_decisions only tells the engine what the person decided, and the
engine applies an accepted guideline from its next call on, and drops a withdrawn one. Guidelines too are kept apart from
the reports (guidelines): waiting and accepted ones are never cut, and the page still shows them once their report is
gone; rejected and withdrawn ones are cut to the last MAX_DONE.

Forgetting reaches here too: when memories are forgotten, every part of a report that cites one of them goes (an audit
note, a hypothesis, a follow-up item, the copy of a reflection), and their ids leave every list, so nothing forgotten
can be rebuilt from what the engine said about it. A follow-up item whose state ever cited one goes whole: it is not
read again from an earlier report, so forgetting the proof of a close does not reopen it.

Associations (docs/DOT_ASSOCIATIONS_PROTOCOL_2026-12-19.md): the engine joins memories that belong together with
hypotheses whose id starts with ASSOCIATION, each citing 2 to 6 memories. Besides staying in their report, they are kept
apart from the reports, which are cut to the last MAX_REVIEWS: one per set of memories, a later one on the same memories
replacing it and a refuted one removing it. recall adds, after its own selection, the few memories joined to those it
selected (mcp_server.AgentMemory.recall), unless INFINITO_ASSOCIATIONS is off; forgetting a memory removes every
association that cites it.
"""
import html
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, TypeVar

from . import remote_locks

FILE = "cognition.sealed"
MAGIC = b"CGN1"
# "engine" is the engine as a whole, for an engine without children (Dot); the PC engine proposes for each role.
ROLES = ("observer", "investigator", "supervisor", "engine")
VERDICTS = ("supported", "refuted", "untested")
DECISIONS = {"approve": "approved", "reject": "rejected", "revoke": "revoked"}
# review: the PC engine's daily review; diary: the person's day; weekly: the week's review; cycle: a working run.
KINDS = ("review", "diary", "weekly", "cycle")
FOLLOW = ("open", "closed", "dropped")
PERIOD = re.compile(r"\d{4}-\d{2}-\d{2}(/\d{4}-\d{2}-\d{2})?")
MAX_REVIEWS = 400
MAX_ITEMS = 40
MAX_TEXT = 2500
MAX_SHORT = 600
MAX_IDS = 60
MAX_TRACKED = 200
MAX_DONE = 1000  # closed and dropped follow-up items kept, and rejected and withdrawn guidelines
DONE_SHOWN = 20
BRIEFING_SHOWN = 10
ASSOCIATION = "asoc"  # how the id of a hypothesis that joins memories starts
JOINED = (2, 6)  # how many memories one association joins
MAX_ASSOCIATIONS = 5000

TOOL_DESCRIPTIONS = {
    "cognition_report": "Only for the user's cognitive engine (INFINITO's engine on their PC, or the assistant they "
                        "chose to be it, such as Dot): keep one run's report so the user reads it in full on their "
                        "memory page. review is JSON: run (its unique id; a run already kept is never kept twice, so "
                        "send it again if unsure it arrived), kind (review, diary, weekly or cycle), period "
                        "(2026-12-13, or 2026-12-14/2026-12-20 for a week), summary, reflection (the id that "
                        "reflection_add gave you, text, advice, questions, sources), coverage (read, limits), audit, "
                        "hypotheses (id, statement, falsifier, verdict, why, ids), follow_up, costs and proposals (id, "
                        "target_role engine, guideline, rationale, test). A hypothesis whose id starts with asoc joins "
                        "2 to 6 memories that belong together (statement: what joins them), and recall brings them "
                        "together from then on; the same ids with verdict refuted remove it. follow_up is what you "
                        "track from one run to the next: items {id, text, status open|closed|dropped, ids, note, "
                        "project}; read cognition_follow_ups first; what an update leaves out stays as it was; "
                        "close an item only "
                        "with the ids of the memories that show it done, drop it only with a note saying why. No tool "
                        "decides on a guideline: only the user, on their page.",
    "cognition_decisions": "Only for the user's cognitive engine: what the user decided, on their memory page, about each "
                           "guideline the engine proposed (pending, approved, rejected or revoked), as JSON.",
    "cognition_follow_ups": "Only for the user's cognitive engine: what it follows from one run to the next, each item "
                            "with its latest status (open, closed or dropped), and its last report of each kind, as "
                            "JSON. Read it at the start of a run, then change the items in that run's cognition_report.",
}
TOOL_HINTS = {
    "cognition_report": {"title": "Keep the engine's report", "readOnlyHint": False, "destructiveHint": False,
                         "idempotentHint": True, "openWorldHint": False},
    "cognition_decisions": {"title": "The user's decisions on the engine's guidelines", "readOnlyHint": True,
                            "openWorldHint": False},
    "cognition_follow_ups": {"title": "What the engine is following", "readOnlyHint": True, "openWorldHint": False},
}
NEEDS_ACCOUNT = "The cognitive engine needs an INFINITO account with sign-in; this memory uses a private address."

TEXT = {
    "es": {
        "nav_cognition": "Motor cognitivo", "cognition_title": "Motor cognitivo",
        "cognition_note": "Lo que tu motor cognitivo deja en cada ejecución, sea el de tu PC o el asistente que elegiste "
                          "(Dot): sus revisiones, el diario de tu día, la revisión semanal y sus ciclos de trabajo, con lo "
                          "que leyó, su reflexión, lo que sigue abierto y lo que costó. Las pautas que propone no se "
                          "aplican hasta que tú las aceptas aquí; una aceptada se puede retirar.",
        "cognition_empty": "Tu motor cognitivo aún no ha dejado ninguna revisión.",
        "cognition_kinds": {"review": "Revisión", "diary": "Diario", "weekly": "Revisión semanal", "cycle": "Ciclo"},
        "cognition_of_day": "del {day}", "cognition_of_range": "del {start} al {end}",
        "cognition_tracking": "Seguimiento",
        "cognition_tracking_note": "Lo que el motor sigue de un día a otro. Solo lo cierra con los recuerdos que "
                                   "prueban que está hecho, y solo lo descarta diciendo por qué.",
        "cognition_tracking_none": "Nada abierto ahora.",
        "cognition_tracking_done": "Cerrados y descartados",
        "cognition_tracking_here": "Seguimiento en esta ejecución",
        "cognition_follow": {"open": "abierto", "closed": "cerrado", "dropped": "descartado"},
        "cognition_since": "desde el {day}", "cognition_evidence": "{n} prueba(s)",
        "cognition_read_line": "Leyó {read} recuerdos.", "cognition_undeclared": "No dijo qué cubrió.",
        "cognition_notice": "Tu motor cognitivo dejó una revisión nueva{when}{waiting}.",
        "cognition_notice_waiting": " con {n} pauta(s) esperando tu decisión",
        "cognition_notice_only_waiting": "Hay {n} pauta(s) del motor cognitivo esperando tu decisión.",
        "cognition_notice_go": "Léela y decide",
        "cognition_new": "Nueva", "cognition_by": "por",
        "cognition_summary": "Lo que te dice el supervisor", "cognition_summary_plain": "Resumen",
        "cognition_reflection": "Su reflexión",
        "cognition_reflection_link": "verla en Reflexiones", "cognition_advice": "Consejo que se da",
        "cognition_questions": "Preguntas abiertas", "cognition_coverage": "Cobertura",
        "cognition_coverage_line": "Leyó {read} recuerdos nuevos (INFINITO informó de {reported}); sin citar por "
                                   "nadie: {nobody}.",
        "cognition_complete": "El supervisor tuvo el día entero.", "cognition_limits": "Límites",
        "cognition_audit": "Auditoría de los hijos", "cognition_hypotheses": "Hipótesis y veredictos",
        "cognition_refuted_by": "La refutaría", "cognition_rests_on": "Se apoya en",
        "cognition_verdicts": {"supported": "apoyada", "refuted": "refutada", "untested": "sin probar"},
        "cognition_hypothesis_note": "Una hipótesis apoyada sigue siendo una hipótesis.",
        "cognition_costs": "Coste", "cognition_costs_line": "{spent} € de un tope de {cap} € ese día.",
        "cognition_proposals": "Pautas que propone", "cognition_for": "para el",
        "cognition_older": "Pautas de informes anteriores",
        "cognition_roles": {"observer": "observador", "investigator": "investigador", "supervisor": "supervisor",
                            "engine": "motor"},
        "cognition_why": "Por qué", "cognition_test": "Cómo se comprobaría",
        "cognition_status": {"pending": "esperando tu decisión", "approved": "aceptada", "rejected": "rechazada",
                             "revoked": "retirada"},
        "cognition_note_label": "Nota para el motor (opcional)",
        "cognition_approve": "Aceptar", "cognition_reject": "Rechazar", "cognition_revoke": "Retirar",
        "cognition_done": {"approved": "Pauta aceptada: el motor la aplicará desde su próxima llamada.",
                           "rejected": "Pauta rechazada: no se aplicará.",
                           "revoked": "Pauta retirada: el motor dejará de aplicarla."},
        "cognition_gone": "Esa pauta ya no está o ya se decidió.",
        "cognition_refused": "La nota parecía contener un secreto y no se guardó. No la repitas.",
    },
    "en": {
        "nav_cognition": "Cognitive engine", "cognition_title": "Cognitive engine",
        "cognition_note": "What your cognitive engine leaves on each run, whether the one on your PC or the assistant you "
                          "chose (Dot): its reviews, the diary of your day, the weekly review and its working cycles, "
                          "with what it read, its reflection, what is still open and what it cost. The guidelines it "
                          "proposes apply only once you accept them here; an accepted one can be withdrawn.",
        "cognition_empty": "Your cognitive engine has not left any review yet.",
        "cognition_kinds": {"review": "Review", "diary": "Diary", "weekly": "Weekly review", "cycle": "Cycle"},
        "cognition_of_day": "of {day}", "cognition_of_range": "from {start} to {end}",
        "cognition_tracking": "Follow-up",
        "cognition_tracking_note": "What the engine follows from one day to the next. It closes an item only with the "
                                   "memories that show it done, and drops one only saying why.",
        "cognition_tracking_none": "Nothing open now.",
        "cognition_tracking_done": "Closed and dropped",
        "cognition_tracking_here": "Follow-up in this run",
        "cognition_follow": {"open": "open", "closed": "closed", "dropped": "dropped"},
        "cognition_since": "since {day}", "cognition_evidence": "{n} proof(s)",
        "cognition_read_line": "It read {read} memories.", "cognition_undeclared": "It did not say what it covered.",
        "cognition_notice": "Your cognitive engine left a new review{when}{waiting}.",
        "cognition_notice_waiting": " with {n} guideline(s) waiting for your decision",
        "cognition_notice_only_waiting": "{n} guideline(s) from the cognitive engine wait for your decision.",
        "cognition_notice_go": "Read it and decide",
        "cognition_new": "New", "cognition_by": "by",
        "cognition_summary": "What the supervisor tells you", "cognition_summary_plain": "Summary",
        "cognition_reflection": "Its reflection",
        "cognition_reflection_link": "see it in Reflections", "cognition_advice": "Advice it gives itself",
        "cognition_questions": "Open questions", "cognition_coverage": "Coverage",
        "cognition_coverage_line": "It read {read} new memories (INFINITO reported {reported}); cited by no one: "
                                   "{nobody}.",
        "cognition_complete": "The supervisor had the whole day.", "cognition_limits": "Limits",
        "cognition_audit": "Audit of its children", "cognition_hypotheses": "Hypotheses and verdicts",
        "cognition_refuted_by": "Would be refuted by", "cognition_rests_on": "Rests on",
        "cognition_verdicts": {"supported": "supported", "refuted": "refuted", "untested": "untested"},
        "cognition_hypothesis_note": "A supported hypothesis is still a hypothesis.",
        "cognition_costs": "Cost", "cognition_costs_line": "€{spent} of a €{cap} cap that day.",
        "cognition_proposals": "Guidelines it proposes", "cognition_for": "for the",
        "cognition_older": "Guidelines from earlier reports",
        "cognition_roles": {"observer": "observer", "investigator": "investigator", "supervisor": "supervisor",
                            "engine": "engine"},
        "cognition_why": "Why", "cognition_test": "How it would be checked",
        "cognition_status": {"pending": "waiting for your decision", "approved": "accepted", "rejected": "rejected",
                             "revoked": "withdrawn"},
        "cognition_note_label": "Note for the engine (optional)",
        "cognition_approve": "Accept", "cognition_reject": "Reject", "cognition_revoke": "Withdraw",
        "cognition_done": {"approved": "Guideline accepted: the engine applies it from its next call.",
                           "rejected": "Guideline rejected: it will not apply.",
                           "revoked": "Guideline withdrawn: the engine stops applying it."},
        "cognition_gone": "That guideline is gone or already decided.",
        "cognition_refused": "The note looked like it held a secret and was not kept. Do not repeat it.",
    },
}

T = TypeVar("T")
_locks: Dict[str, threading.Lock] = {}
_guard = threading.Lock()


class Refused(ValueError):
    """What a call asked cannot be done; its message is what the agent is told."""


def _lock_of(folder: Path) -> threading.Lock:
    with _guard:
        return _locks.setdefault(remote_locks.key(folder), threading.Lock())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _empty() -> dict:
    return {"reviews": [], "associations": [], "tracked": {}, "tracked_through": "", "guidelines": {}}


def _read(folder: Path, key: bytes, account: str) -> dict:
    from .remote_accounts import _unseal

    path = Path(folder) / FILE
    if not path.exists():
        return _empty()
    blob = path.read_bytes()
    plain = _unseal(key, blob[len(MAGIC):], f"cognition:{account}") if blob.startswith(MAGIC) else None
    if plain is None:
        raise ValueError(f"{path} is not this memory's cognitive engine.")
    data = {**_empty(), **json.loads(plain.decode("utf-8"))}
    for review in data["reviews"]:  # kept before reports had a kind (14/12/2026): the PC engine's reviews
        review.setdefault("kind", "review")
        review.setdefault("period", "")
        review.setdefault("follow_up", [])
        review["coverage"].setdefault("declared", True)
    _catch_up(data)
    _catch_up_guidelines(data)
    return data


def _catch_up_guidelines(data: dict) -> None:
    """Takes into the state the guidelines only a report has: all of them for a file kept before the state was, and what
    a server running the code of before added or decided since (the later decision wins)."""
    for review in data["reviews"]:
        for proposal in review["proposals"]:
            kept = data["guidelines"].get(proposal["id"])
            if kept is None or proposal["decided_at"] > kept["decided_at"]:
                data["guidelines"][proposal["id"]] = dict(proposal)


def _catch_up(data: dict) -> None:
    """Brings the state of the follow-up items up to the last report: all of them for a file kept before the state was
    (23/12/2026), and those a server running the code of before added since."""
    ids = [review["id"] for review in data["reviews"]]
    start = ids.index(data["tracked_through"]) + 1 if data["tracked_through"] in ids else 0
    for review in data["reviews"][start:]:
        _track(data, review)


def _track(data: dict, review: dict) -> None:
    """What one report says of its items becomes their state. cited is every memory the item's state ever cited: its
    text may come from any of them."""
    tracked = data["tracked"]
    for item in review["follow_up"]:
        before = tracked.get(item["id"], {})
        tracked[item["id"]] = {**item, "since": before.get("since", review["at"]), "at": review["at"],
                               "run": review["run"], "cited": sorted({*before.get("cited", []), *item["ids"]})}
    done = sorted((i for i in tracked.values() if i["status"] != "open"), key=lambda i: i["at"], reverse=True)
    for item in done[MAX_DONE:]:
        del tracked[item["id"]]
    data["tracked_through"] = review["id"]


def _write(folder: Path, key: bytes, account: str, data: dict) -> None:
    from .remote_accounts import _seal

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data["reviews"] = data["reviews"][-MAX_REVIEWS:]
    done = sorted((p for p in data.get("guidelines", {}).values() if p["status"] in ("rejected", "revoked")),
                  key=lambda p: p["decided_at"], reverse=True)
    for proposal in done[MAX_DONE:]:
        del data["guidelines"][proposal["id"]]
    data["associations"] = data.get("associations", [])[-MAX_ASSOCIATIONS:]
    temporary = folder / (FILE + ".tmp")
    temporary.write_bytes(MAGIC + _seal(key, json.dumps(data, ensure_ascii=False).encode("utf-8"), f"cognition:{account}"))
    os.chmod(temporary, 0o600)
    temporary.replace(folder / FILE)


def read(folder: Path, key: bytes, account: str) -> dict:
    with _lock_of(folder):
        return _read(folder, key, account)


def change(folder: Path, key: bytes, account: str, action: Callable[[dict], T]) -> T:
    """Runs action on the reviews and keeps what it changed, one change at a time; if it raises, nothing is written."""
    with _lock_of(folder):
        data = _read(folder, key, account)
        result = action(data)
        _write(folder, key, account, data)
        return result


def _clean(value, limit: int, what: str) -> str:
    from .safety import SensitiveInformationFilter
    from .types import SafetyLevel

    text = str(value or "").strip()[:limit]
    if text and SensitiveInformationFilter().inspect(text).level == SafetyLevel.FORBIDDEN:
        raise Refused(f"Not kept: the {what} looks like it holds a secret, and secrets never go in a review. Do not "
                      "repeat it.")
    return text


def _ids(value) -> List[str]:
    return [str(v).strip()[:64] for v in (value if isinstance(value, list) else []) if str(v).strip()][:MAX_IDS]


def _number(value) -> float:
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return 0.0


# What the engine does

def report(data: dict, app: Optional[str], review: dict) -> dict:
    """Keep one report as the engine sent it, cleaned and bounded. A run already kept is not kept twice."""
    if not isinstance(review, dict):
        raise Refused("Not kept: review is the engine's JSON report.")
    run = _clean(review.get("run"), 40, "run")
    if not run:
        raise Refused("Not kept: the review needs its run.")
    if any(r["run"] == run for r in data["reviews"]):
        raise Refused(f"Already kept: the review of run {run} is on the user's page.")
    kind = review.get("kind") or "review"
    if kind not in KINDS:
        raise Refused(f"Not kept: kind is one of {', '.join(KINDS)}.")
    period = str(review.get("period") or "").strip()
    if period and not PERIOD.fullmatch(period):
        raise Refused("Not kept: period looks like 2026-12-13, or 2026-12-14/2026-12-20 for a week.")
    taken = set(data["guidelines"]) | {p["id"] for r in data["reviews"] for p in r["proposals"]}
    reflection = review.get("reflection") if isinstance(review.get("reflection"), dict) else {}
    coverage = review.get("coverage") if isinstance(review.get("coverage"), dict) else {}
    costs = review.get("costs") if isinstance(review.get("costs"), dict) else {}
    kept = {
        "id": secrets.token_hex(4), "at": _now(), "run": run, "by": app or "an app", "kind": kind, "period": period,
        "summary": _clean(review.get("summary"), MAX_TEXT, "summary"),
        "reflection": {"id": _clean(reflection.get("id"), 16, "reflection id"),
                       "text": _clean(reflection.get("text"), MAX_TEXT, "reflection"),
                       "advice": _clean(reflection.get("advice"), MAX_SHORT, "advice"),
                       "questions": [_clean(q, 300, "question") for q in (reflection.get("questions") or [])[:5]],
                       "sources": _ids(reflection.get("sources")), "model": _clean(reflection.get("model"), 60, "model")},
        "coverage": {"read": int(_number(coverage.get("read"))), "reported": int(_number(coverage.get("reported"))),
                     "nobody": int(_number(coverage.get("nobody"))),
                     "limits": [_clean(x, 300, "limit") for x in (coverage.get("limits") or [])[:10]],
                     "declared": bool(coverage)},
        "audit": [{"role": _clean(a.get("role"), 20, "role"), "issue": _clean(a.get("issue"), 20, "issue"),
                   "note": _clean(a.get("note"), MAX_SHORT * 2, "note"), "ids": _ids(a.get("ids"))}
                  for a in (review.get("audit") or [])[:MAX_ITEMS] if isinstance(a, dict)],
        "hypotheses": [{"id": _clean(h.get("id"), 12, "id"), "statement": _clean(h.get("statement"), MAX_SHORT, "statement"),
                        "falsifier": _clean(h.get("falsifier"), MAX_SHORT, "falsifier"),
                        "verdict": h.get("verdict") if h.get("verdict") in VERDICTS else "untested",
                        "why": _clean(h.get("why"), MAX_SHORT * 2, "verdict"), "ids": _ids(h.get("ids"))}
                       for h in (review.get("hypotheses") or [])[:MAX_ITEMS] if isinstance(h, dict)],
        "costs": {"spent_eur": _number(costs.get("spent_eur")), "cap_eur": _number(costs.get("cap_eur"))},
        "follow_up": _follow_up(data, review.get("follow_up")),
        "proposals": [],
        "seen": False,
    }
    for proposal in (review.get("proposals") or [])[:MAX_ITEMS]:
        if not isinstance(proposal, dict) or proposal.get("target_role") not in ROLES:
            continue
        pid = _clean(proposal.get("id"), 40, "id")
        guideline = _clean(proposal.get("guideline"), MAX_SHORT, "guideline")
        if not pid or not guideline or pid in taken:
            continue
        taken.add(pid)
        kept["proposals"].append({"id": pid, "target_role": proposal["target_role"], "guideline": guideline,
                                  "rationale": _clean(proposal.get("rationale"), MAX_SHORT, "rationale"),
                                  "test": _clean(proposal.get("test"), MAX_SHORT, "test"),
                                  "status": "pending", "decided_at": "", "note": ""})
    data["reviews"].append(kept)
    data["guidelines"].update((p["id"], dict(p)) for p in kept["proposals"])
    _track(data, kept)
    _associate(data, kept)
    return kept


def joins(hypothesis: dict) -> List[str]:
    """The memories a hypothesis joins, if it is an association (its id starts with ASSOCIATION), else none."""
    joined = sorted(set(hypothesis.get("ids") or []))
    association = str(hypothesis.get("id", "")).casefold().startswith(ASSOCIATION)
    return joined if association and JOINED[0] <= len(joined) <= JOINED[1] else []


def _associate(data: dict, kept: dict) -> None:
    """The run's associations, kept apart from its report: one per set of memories, the latest replacing the earlier,
    a refuted one removing it. One without a statement is not kept: recall would not be able to say why."""
    for hypothesis in kept["hypotheses"]:
        joined = joins(hypothesis)
        if not joined or (hypothesis["verdict"] != "refuted" and not hypothesis["statement"]):
            continue
        data["associations"] = [a for a in data["associations"] if a["ids"] != joined]
        if hypothesis["verdict"] != "refuted":
            data["associations"].append({"ids": joined, "statement": hypothesis["statement"], "at": kept["at"],
                                         "run": kept["run"], "by": kept["by"]})


def associations(data: dict) -> List[dict]:
    """Every association kept, oldest first: the memories it joins (ids), why (statement), when, from which run."""
    return list(data["associations"])


def associations_on() -> bool:
    """recall uses the associations unless the server sets INFINITO_ASSOCIATIONS to off."""
    return os.environ.get("INFINITO_ASSOCIATIONS", "on").strip().casefold() not in ("off", "0", "false", "no")


def _follow_up(data: dict, items) -> List[dict]:
    """The follow-up items of one report: new ones with their text, known ones by id with what changed."""
    earlier, kept, seen = tracking(data), [], set()
    for item in (items if isinstance(items, list) else [])[:MAX_ITEMS]:
        if not isinstance(item, dict):
            continue
        fid = _clean(item.get("id"), 40, "follow-up id")
        if not fid or fid in seen:
            continue
        seen.add(fid)
        before = earlier.get(fid, {})
        status = item.get("status") or before.get("status", "open")
        if status not in FOLLOW:
            raise Refused(f"Not kept: the status of follow-up {fid} is one of {', '.join(FOLLOW)}.")
        text = _clean(item.get("text"), MAX_SHORT, "follow-up") or before.get("text", "")
        same = before if status == before.get("status") else {}  # a new status brings its own proof and reason
        ids = _ids(item["ids"]) if item.get("ids") is not None else list(same.get("ids", []))
        note = (_clean(item["note"], MAX_SHORT, "follow-up note") if item.get("note") is not None
                else same.get("note", ""))
        if not text:
            raise Refused(f"Not kept: follow-up {fid} is new, so it needs its text.")
        if status == "closed" and not ids:
            raise Refused(f"Not kept: follow-up {fid} closes only with the ids of the memories that show it done.")
        if status == "dropped" and not note:
            raise Refused(f"Not kept: follow-up {fid} is dropped only with a note saying why.")
        kept.append({"id": fid, "text": text, "status": status, "ids": ids, "note": note,
                     "project": _clean(item.get("project"), 80, "project") or before.get("project", "")})
    return kept


def tracking(data: dict) -> Dict[str, dict]:
    """The latest state of every follow-up item, oldest first."""
    return {fid: {k: v for k, v in item.items() if k != "cited"} for fid, item in data["tracked"].items()}


def follow_ups(data: dict) -> str:
    """For the engine: every item with its latest state, open ones first, and its last report of each kind."""
    items = list(tracking(data).values())
    items = [i for i in items if i["status"] == "open"] + sorted(
        (i for i in items if i["status"] != "open"), key=lambda i: i["at"], reverse=True)
    last = {}
    for review in data["reviews"]:
        last[review["kind"]] = {"run": review["run"], "period": review["period"], "at": review["at"],
                                "read_by_user": review["seen"]}
    return json.dumps({"follow_up": items[:MAX_TRACKED], "last": last, "associations": len(data["associations"])},
                      ensure_ascii=False)


def summary(data: dict, issuer: str, project: Optional[str] = None) -> str:
    """What an app's briefing says of the engine: reports the user has not read, guidelines waiting, what is open."""
    wanted = (project or "").strip().casefold()
    unread = [r for r in data["reviews"] if not r["seen"]] if not wanted else []
    opened = [i for i in tracking(data).values() if i["status"] == "open"
              and (not wanted or i["project"].casefold() == wanted)]
    pending = waiting(data) if not wanted else 0
    if not unread and not opened and not pending:
        return ""
    lines = ["From the user's cognitive engine (its notes, not facts):"]
    if unread:
        lines.append(f"- {len(unread)} report(s) the user has not read yet: " + "; ".join(
            f"{r['kind']}{' ' + r['period'] if r['period'] else ''} by {r['by']}" for r in unread[-BRIEFING_SHOWN:]) + ".")
    if pending:
        lines.append(f"- {pending} guideline(s) wait for the user's decision.")
    if opened:
        lines.append(f"- {len(opened)} follow-up item(s) open:")
        lines.extend(f"  [{i['id']}] {i['text']} (since {i['since'][:10]})" for i in opened[-BRIEFING_SHOWN:])
    lines.append(f"The user reads them, and decides on guidelines, at {issuer}/memory?view=cognition.")
    return "\n".join(lines)


def decisions(data: dict) -> str:
    """Every guideline proposed and the person's word on it, for the engine."""
    return json.dumps([{"id": p["id"], "target_role": p["target_role"], "status": p["status"],
                        "decided_at": p["decided_at"], "note": p["note"]}
                       for p in data["guidelines"].values()], ensure_ascii=False)


def drop_citing(data: dict, forgotten: Sequence[str]) -> int:
    """Forgetting reaches the reviews: every part citing a forgotten memory goes, and its id from every list; and
    every association joining one."""
    gone = set(forgotten)
    associated = [a for a in data["associations"] if not gone & set(a["ids"])]
    changed = len(data["associations"]) - len(associated)
    data["associations"] = associated
    for fid in [fid for fid, item in data["tracked"].items() if gone & set(item["cited"])]:
        del data["tracked"][fid]
        changed += 1
    for review in data["reviews"]:
        for part in ("audit", "hypotheses", "follow_up"):
            kept = [item for item in review[part] if not gone & set(item["ids"])]
            changed += len(review[part]) - len(kept)
            review[part] = kept
        if gone & set(review["reflection"]["sources"]):
            review["reflection"].update(text="", advice="", questions=[], sources=[])
            changed += 1
    return changed


# What the person does, on their page

def decide(data: dict, proposal_id: str, action: str, note: str = "") -> str:
    status = DECISIONS.get(action)
    proposal = data["guidelines"].get(proposal_id)
    allowed = {"approved": ("pending",), "rejected": ("pending",), "revoked": ("approved",)}
    if status is None or proposal is None or proposal["status"] not in allowed[status]:
        raise Refused("gone")
    proposal.update(status=status, decided_at=_now(), note=_clean(note, MAX_SHORT, "note"))
    for review in data["reviews"]:  # the copy its report shows
        for copy in review["proposals"]:
            if copy["id"] == proposal_id:
                copy.update(proposal)
    return status


def mark_seen(data: dict) -> None:
    for review in data["reviews"]:
        review["seen"] = True


def unseen(data: dict) -> int:
    return sum(not review["seen"] for review in data["reviews"])


def waiting(data: dict) -> int:
    return sum(p["status"] == "pending" for p in data["guidelines"].values())


def notice(t: dict, data: dict) -> str:
    """The line every page shows while a review is unread or a guideline waits."""
    new, pending = [r for r in data["reviews"] if not r["seen"]], waiting(data)
    if not new and not pending:
        return ""
    if new:
        when = f" ({_date(new[-1]['at'])})"
        text = t["cognition_notice"].format(when=when, waiting=t["cognition_notice_waiting"].format(n=pending)
                                            if pending else "")
    else:
        text = t["cognition_notice_only_waiting"].format(n=pending)
    return (f'<p class="ok" role="status" style="margin:0 0 1rem">{html.escape(text)} '
            f'<a href="/memory?view=cognition">{t["cognition_notice_go"]} →</a></p>')


def _date(at: str) -> str:
    try:
        return datetime.fromisoformat(at).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return at[:16]


def _day(day: str) -> str:
    try:
        return datetime.fromisoformat(day).strftime("%d/%m/%Y")
    except ValueError:
        return day[:10]


def _kind(t: dict, review: dict) -> str:
    """«Diario del 13/12/2026», «Revisión semanal del 14/12/2026 al 20/12/2026», «Revisión»."""
    name, period = t["cognition_kinds"][review["kind"]], review["period"]
    if not period:
        return name
    start, _, end = period.partition("/")
    when = (t["cognition_of_range"].format(start=_day(start), end=_day(end)) if end
            else t["cognition_of_day"].format(day=_day(start)))
    return f"{name} {when}"


def _follow_line(t: dict, item: dict, *, since: bool = False) -> str:
    e = html.escape
    bits = [f'<i>{t["cognition_follow"][item["status"]]}</i>']
    if since:
        bits.append(t["cognition_since"].format(day=_day(item["since"])))
    if item["project"]:
        bits.append(e(item["project"]))
    if item["ids"]:
        bits.append(t["cognition_evidence"].format(n=len(item["ids"])))
    note = f'<br><span class="meta">{e(item["note"])}</span>' if item["note"] else ""
    return f'<li><b>{e(item["id"])}</b> {e(item["text"])} <span class="meta">· {" · ".join(bits)}</span>{note}</li>'


def _tracking_part(t: dict, data: dict) -> str:
    """What the engine follows, across its runs: open items, then the last ones it closed or dropped."""
    items = list(tracking(data).values())
    if not items:
        return ""
    opened = [i for i in items if i["status"] == "open"]
    done = sorted((i for i in items if i["status"] != "open"), key=lambda i: i["at"], reverse=True)[:DONE_SHOWN]
    part = [f'<section class="memo" id="seguimiento"><div><h2>{t["cognition_tracking"]}</h2>'
            f'<p class="meta">{t["cognition_tracking_note"]}</p>',
            f'<ul>{"".join(_follow_line(t, i, since=True) for i in opened)}</ul>' if opened
            else f'<p>{t["cognition_tracking_none"]}</p>']
    if done:
        part.append(f'<details><summary>{t["cognition_tracking_done"]} ({len(done)})</summary>'
                    f'<ul>{"".join(_follow_line(t, i) for i in done)}</ul></details>')
    return "".join(part) + "</div></section>"


def _coverage_line(t: dict, review: dict) -> str:
    e, coverage = html.escape, review["coverage"]
    limits = (f'<b>{t["cognition_limits"]}:</b> ' + "; ".join(e(x) for x in coverage["limits"])
              if coverage["limits"] else "")
    if review["kind"] == "review":  # the PC engine counts what the supervisor had in front of it
        return (e(t["cognition_coverage_line"].format(read=coverage["read"], reported=coverage["reported"],
                                                      nobody=coverage["nobody"]))
                + " " + (limits or e(t["cognition_complete"])))
    if not coverage["declared"]:
        return e(t["cognition_undeclared"])
    read = e(t["cognition_read_line"].format(read=coverage["read"])) if coverage["read"] else ""
    return " ".join(x for x in (read, limits) if x) or e(t["cognition_undeclared"])


def _guideline_card(t: dict, p: dict, csrf: str, hidden_fields) -> str:
    """One guideline, with the buttons that decide on it while it can still be decided."""
    e = html.escape
    pid = e(p["id"])
    card = (f'<div class="memo"><div><p><b>{pid}</b> {t["cognition_for"]} '
            f'<b>{e(t["cognition_roles"][p["target_role"]])}</b> · <i>{t["cognition_status"][p["status"]]}</i></p>'
            f'<p style="white-space:pre-wrap">{e(p["guideline"])}</p>'
            + (f'<p class="meta"><b>{t["cognition_why"]}:</b> {e(p["rationale"])}</p>' if p["rationale"] else "")
            + (f'<p class="meta"><b>{t["cognition_test"]}:</b> {e(p["test"])}</p>' if p["test"] else "")
            + (f'<p class="meta">{e(p["note"])}</p>' if p["note"] else ""))
    if p["status"] in ("pending", "approved"):
        buttons = (f'<button class="quiet" type="submit" name="action" value="cognition_approve">'
                   f'{t["cognition_approve"]}</button><button class="bad-quiet" type="submit" name="action" '
                   f'value="cognition_reject">{t["cognition_reject"]}</button>'
                   if p["status"] == "pending" else
                   f'<button class="bad-quiet" type="submit" name="action" value="cognition_revoke">'
                   f'{t["cognition_revoke"]}</button>')
        card += (f'<form method="post" action="/memory">{hidden_fields(csrf=csrf, id=p["id"])}'
                 f'<label for="n-{pid}" class="meta">{t["cognition_note_label"]}</label>'
                 f'<textarea id="n-{pid}" name="text" style="min-height:2.5rem"></textarea>'
                 f'<div class="actions">{buttons}</div></form>')
    return card + "</div></div>"


def body(t: dict, data: dict, csrf: str, hidden_fields, *, message: str = "", error: str = "") -> str:
    e = html.escape
    parts = [f'<p class="ok" role="status">{e(message)}</p>' if message else "",
             f'<p class="error" role="alert">{e(error)}</p>' if error else "",
             f'<p class="note">{t["cognition_note"]}</p>']
    if not data["reviews"]:
        return "".join(parts) + f'<p>{t["cognition_empty"]}</p>'
    parts.append(_tracking_part(t, data))
    shown = {p["id"] for r in data["reviews"] for p in r["proposals"]}
    older = [p for p in data["guidelines"].values()
             if p["id"] not in shown and p["status"] in ("pending", "approved")]
    if older:
        parts.append(f'<section class="memo"><div><h2>{t["cognition_older"]}</h2>'
                     + "".join(_guideline_card(t, p, csrf, hidden_fields) for p in older) + "</div></section>")
    for review in reversed(data["reviews"]):
        head = [f'<b>{e(_kind(t, review))}</b>', _date(review["at"]), f'{t["cognition_by"]} {e(review["by"])}']
        if not review["seen"]:
            head.insert(0, f'<b>{t["cognition_new"]}</b>')
        card = [f'<p class="meta">{" · ".join(head)}</p>']
        if review["summary"]:  # only the PC engine has a supervisor
            heading = t["cognition_summary"] if review["kind"] == "review" else t["cognition_summary_plain"]
            card.append(f'<h3>{heading}</h3><p style="white-space:pre-wrap">{e(review["summary"])}</p>')
        reflection = review["reflection"]
        if reflection["text"]:
            link = (f' · <a href="/memory?view=reflections#r-{e(reflection["id"])}">{t["cognition_reflection_link"]}</a>'
                    if reflection["id"] else "")
            model = f' ({e(reflection["model"])})' if reflection["model"] else ""
            card.append(f'<h3>{t["cognition_reflection"]}{model}</h3>'
                        f'<p style="white-space:pre-wrap">{e(reflection["text"])}</p>')
            if reflection["advice"]:
                card.append(f'<p class="meta"><b>{t["cognition_advice"]}:</b> {e(reflection["advice"])}</p>')
            if reflection["questions"]:
                card.append(f'<p class="meta"><b>{t["cognition_questions"]}:</b></p><ul class="meta">'
                            + "".join(f"<li>{e(q)}</li>" for q in reflection["questions"]) + "</ul>")
            card.append(f'<p class="meta">{t["cognition_rests_on"]}: {len(reflection["sources"])}{link}</p>')
        card.append(f'<h3>{t["cognition_coverage"]}</h3><p class="meta">{_coverage_line(t, review)}</p>')
        if review["audit"]:
            card.append(f'<h3>{t["cognition_audit"]}</h3><ul class="meta">' + "".join(
                f'<li><b>{e(t["cognition_roles"].get(a["role"], a["role"]))}</b> · {e(a["issue"])}: {e(a["note"])}</li>'
                for a in review["audit"]) + "</ul>")
        if review["hypotheses"]:
            items = "".join(
                f'<li><b>{e(h["id"])}</b> {e(h["statement"])}<br><span class="meta">{t["cognition_refuted_by"]}: '
                f'{e(h["falsifier"]) or "—"} · <b>{t["cognition_verdicts"][h["verdict"]]}</b>'
                f'{": " + e(h["why"]) if h["why"] else ""}</span></li>' for h in review["hypotheses"])
            card.append(f'<h3>{t["cognition_hypotheses"]}</h3><ul>{items}</ul>'
                        f'<p class="meta">{t["cognition_hypothesis_note"]}</p>')
        if review["follow_up"]:
            card.append(f'<h3>{t["cognition_tracking_here"]}</h3>'
                        f'<ul>{"".join(_follow_line(t, i) for i in review["follow_up"])}</ul>')
        if review["costs"]["spent_eur"] or review["costs"]["cap_eur"]:  # an engine that says nothing of cost
            card.append(f'<h3>{t["cognition_costs"]}</h3><p class="meta">'
                        + e(t["cognition_costs_line"].format(spent=f'{review["costs"]["spent_eur"]:.3f}',
                                                             cap=f'{review["costs"]["cap_eur"]:.2f}')) + "</p>")
        if review["proposals"]:
            card.append(f'<h3>{t["cognition_proposals"]}</h3>')
            card.extend(_guideline_card(t, p, csrf, hidden_fields) for p in review["proposals"])
        parts.append(f'<article class="memo" id="c-{e(review["id"])}"><div>{"".join(card)}</div></article>')
    return "".join(parts)
