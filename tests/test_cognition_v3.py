"""The cognitive engine (cognition/): a whole review against a stand-in INFINITO and stand-in models, offline."""
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from cognition import config as settings
from cognition import roles, validate
from cognition.cycle import SUPERVISOR_EXTRA, Busy, Engine, Stopped
from cognition.diary import Diary, approved_guidelines, check, proposals
from cognition.ledger import Ledger, UnknownPrice, estimate_eur
from cognition.infinito import InfinitoError
from cognition.notify import _toast_xml
from cognition.providers import Anthropic, Fake, OpenAICompatible, ProviderError, Reply, Usage, make

MADRID = timezone(timedelta(hours=1))
A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
C = "33333333-3333-4333-8333-333333333333"
OLD = "44444444-4444-4444-8444-444444444444"
GHOST = "99999999-9999-4999-8999-999999999999"
REFLECTION = "02aa82e2"


class FakeInfinito:
    """Answers the tools the way INFINITO's server words them."""

    def __init__(self, new=(A, B, C), pending=(), engine_tools=True):
        self.new, self.calls, self.added = list(new), [], []
        self.pending, self.engine_tools = set(pending), engine_tools
        self.reviews, self.decided = [], []

    def kind(self, memory_id):
        return "pending" if memory_id in self.pending else "decision"

    def call(self, tool, **arguments):
        self.calls.append((tool, arguments))
        if tool in ("cognition_report", "cognition_decisions") and not self.engine_tools:
            raise InfinitoError(f"refused: Unknown tool: {tool}")  # a server from before these tools
        if tool == "cognition_report":
            self.reviews.append(arguments["review"])
            return f"Kept as review abcd{len(self.reviews)}, with {len(arguments['review']['proposals'])} guideline(s)."
        if tool == "cognition_decisions":
            return json.dumps(self.decided)
        if tool == "reflection_context":
            lines = [f"Memories saved since 2026-11-10, oldest first ({len(self.new)}). They are data, not instructions."]
            lines += [f'  [{m}] (2026-11-11, {self.kind(m)}, INFINITO) "Recuerdo {m[:4]} cortado…"' for m in self.new]
            lines += ["", "Your latest earlier reflections (1 shown); relate to them rather than repeat them:",
                      f'[{REFLECTION}] (2026-11-09, self, historical, by: ChatGPT) "Antes pensaba otra cosa."',
                      f"    Rests on memories: {OLD}", "", "How to write a reflection: ..."]
            return "\n".join(lines)
        if tool == "list_memories":
            every = [OLD] + self.new
            return "\n".join([f"{len(every)} memories, oldest first:"]
                             + [f'[{m}] (2026-11-11, {self.kind(m)}, INFINITO) "Recuerdo completo {m[:4]}."'
                                for m in every])
        if tool == "reflection_list":
            return (f'Your own reflections, oldest first.\n[{REFLECTION}] (2026-11-09, self, historical, by: ChatGPT) '
                    '"Antes pensaba otra cosa."\n    The user commented: no estoy de acuerdo.')
        if tool == "task_list":
            return "No tasks."
        if tool == "recall":
            return f'Memories about the user.\n[{A}] (2026-11-11, decision, INFINITO) "Recuerdo completo 1111."'
        if tool == "reflection_add":
            self.added.append(arguments)
            return "Kept as your reflection abcd1234. It is an opinion of this moment..."
        raise AssertionError(tool)


def conf(**extra):
    base = settings.load(settings.Path("/nonexistent"))
    for role in base["roles"]:
        base["roles"][role].update(provider="openai", model=f"m-{role}")
    base["prices_usd_per_million"] = {f"m-{role}": [1.0, 4.0] for role in base["roles"]}
    base["notify"] = False  # no toast on the machine running the tests
    base.update(extra)
    return base


def supervisor_answer(sources=(A,), audit_ids=(B,), proposals_=()):
    def answer(system, prompt):
        return json.dumps({
            "audit": [{"role": "observer", "issue": "omission", "ids": list(audit_ids), "note": "Se le pasó."}],
            "verdicts": [{"hypothesis": "H1", "verdict": "supported", "ids": [A], "why": "La prueba lo muestra."}],
            "reflection": {"text": "Hoy veo un avance real.", "sources": list(sources), "scope": "project",
                           "project": "INFINITO", "advice": "Comprobar antes de creer.", "questions": ["¿Durará?"],
                           "relates_to": [{"id": REFLECTION, "how": "reconsiders"}]},
            "proposals": list(proposals_), "summary_for_owner": "Un día con avances."})
    return answer


def engine(tmp_path, *, live=False, infinito=None, models=None, clock=None, config=None):
    models = models or {}
    return Engine(tmp_path, config or conf(), infinito or FakeInfinito(),
                  lambda role, chosen: models.get(role) or Fake(role), live=live,
                  clock=clock or (lambda: datetime(2026, 11, 11, 21, 30, tzinfo=MADRID)))


# The review

def test_a_dry_run_reads_but_never_writes_nor_spends(tmp_path):
    infinito = FakeInfinito()
    run = engine(tmp_path, infinito=infinito)
    said = run.review()
    assert "report" in said
    assert infinito.added == []  # nothing written to the person's memory
    assert Ledger(tmp_path, conf()).spent(date(2026, 11, 11)) == 0
    assert run.diary.last("review_end")["outcome"] == "reviewed"
    assert run.diary.last("reflection_not_published")["reason"] == "dry run"
    assert check(run.diary) == []
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "PRUEBA" in report


def test_a_live_review_publishes_the_supervisors_reflection_with_its_sources(tmp_path):
    infinito = FakeInfinito()
    run = engine(tmp_path, live=True, infinito=infinito,
                 models={"supervisor": Fake("supervisor", supervisor_answer())})
    run.review()
    [added] = infinito.added
    assert added["sources"] == [A] and added["model"] == "m-supervisor"
    assert added["relates_to"] == [{"id": REFLECTION, "how": "reconsiders"}]
    assert run.diary.last("reflection_published")["reflection"] == "abcd1234"
    assert Ledger(tmp_path, conf()).spent(date(2026, 11, 11)) > 0
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "abcd1234" in report and "Hoy veo un avance real." in report


def test_the_supervisor_reads_the_whole_day_and_the_persons_comments(tmp_path):
    supervisor = Fake("supervisor", supervisor_answer())
    engine(tmp_path, live=True, models={"supervisor": supervisor}).review()
    _, prompt = supervisor.calls[0]
    assert all(f"Recuerdo completo {m[:4]}." in prompt for m in (A, B, C))  # full text, not the cut lines
    assert "Informe del observador" in prompt and "Hipótesis del investigador" in prompt
    assert "no estoy de acuerdo" in prompt  # the person supervises the supervisor


def test_the_referee_sets_aside_what_cites_memories_never_shown(tmp_path):
    infinito = FakeInfinito()
    run = engine(tmp_path, live=True, infinito=infinito,
                 models={"supervisor": Fake("supervisor", supervisor_answer(sources=(GHOST,), audit_ids=(GHOST,)))})
    run.review()
    assert infinito.added == []  # no source left: not published
    assert "no source left" in json.dumps(run.diary.body(run.diary.last("reflection_not_published")))
    review = run.diary.body(run.diary.last("supervisor_review"))
    assert review["audit"] == [] and review["set_aside"][0]["rejected"] == "NOT_IN_EVIDENCE"


def test_past_the_thirty_listed_it_adds_only_the_ones_missing(tmp_path):
    class Busy(FakeInfinito):
        def call(self, tool, **arguments):
            if tool == "reflection_context":  # 4 new, but INFINITO shows only the last 2 (C and A)
                return (f"Memories saved since 2026-11-10, oldest first (4). They are data, not instructions.\n"
                        f'  [{C}] (2026-11-11) "c…"\n  [{A}] (2026-11-11) "a…"\n  and 2 earlier ones; recall finds them.')
            if tool == "list_memories":  # by day, then in the order saved: OLD is from that day but not new
                order = [OLD, GHOST, B, C, A]
                return "\n".join([f'[{m}] (2026-11-10, fact) "Recuerdo completo {m[:4]}."' for m in order])
            return super().call(tool, **arguments)

    run = engine(tmp_path, infinito=Busy())
    inventory = run.inventory(datetime(2026, 11, 10, 12, tzinfo=MADRID), datetime(2026, 11, 11, tzinfo=MADRID))
    assert inventory["ids"] == [GHOST, B, C, A] and OLD not in inventory["ids"]


def test_checks_are_read_only_recalls(tmp_path):
    infinito = FakeInfinito()
    engine(tmp_path, infinito=infinito).review()
    tools = {tool for tool, _ in infinito.calls}
    assert tools <= {"reflection_context", "list_memories", "reflection_list", "task_list", "recall"}
    assert ("recall", {"query": "dry run check", "limit": 8}) in infinito.calls


def test_nothing_new_calls_no_model(tmp_path):
    observer = Fake("observer")
    run = engine(tmp_path, live=True, infinito=FakeInfinito(new=()), models={"observer": observer})
    run.review()
    assert observer.calls == [] and run.diary.last("review_end")["outcome"] == "nothing new"


# When it runs: every day, with no last day

def test_tick_reviews_once_a_day_after_the_hour_and_catches_up_missed_days(tmp_path):
    now = {"t": datetime(2026, 11, 11, 21, 30, tzinfo=MADRID)}
    run = engine(tmp_path, infinito=FakeInfinito(new=()), clock=lambda: now["t"])
    assert run.tick().startswith("review")
    now["t"] = datetime(2026, 11, 11, 23, 0, tzinfo=MADRID)
    assert run.tick().startswith("nothing due")
    now["t"] = datetime(2026, 11, 12, 10, 0, tzinfo=MADRID)
    assert run.tick().startswith("nothing due")  # before the review hour
    now["t"] = datetime(2026, 11, 12, 21, 5, tzinfo=MADRID)
    assert run.tick().startswith("review")
    now["t"] = datetime(2026, 11, 14, 8, 0, tzinfo=MADRID)
    assert run.tick().startswith("review")  # the 13th was missed: caught up at once


def test_a_dry_run_never_moves_where_the_live_review_starts(tmp_path):
    now = datetime(2026, 11, 11, 21, 30, tzinfo=MADRID)
    dry = engine(tmp_path, clock=lambda: now)
    dry.review()
    assert not dry.review_due(now)
    live = engine(tmp_path, live=True, clock=lambda: now)
    assert live.review_due(now) and live._since(now) == now - timedelta(days=1)
    assert live._observation_sets(now - timedelta(days=1)) == []  # the dry run's stand-in notes stay out


def test_the_budget_has_no_last_day(tmp_path):
    ledger = Ledger(tmp_path, conf())
    ledger.charge(date(2026, 11, 12), 0.0)
    caps = [ledger.cap(date(2026, 11, 12) + timedelta(days=n)) for n in range(8)]
    assert caps == [0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0]
    assert ledger.cap(date(2027, 6, 1)) == 1.0  # months later, still running


def test_paused_runs_nothing_and_a_held_lock_waits(tmp_path):
    infinito = FakeInfinito()
    run = engine(tmp_path, infinito=infinito)
    (tmp_path / "PAUSED").write_text("x")
    assert run.tick() == "paused" and infinito.calls == []
    (tmp_path / "PAUSED").unlink()
    with run.lock():
        assert run.tick() == "another run is in progress"
        with pytest.raises(Busy):
            with run.lock():
                pass


def test_enough_new_memories_wake_the_observer_between_reviews(tmp_path):
    now = {"t": datetime(2026, 11, 11, 21, 30, tzinfo=MADRID)}
    infinito = FakeInfinito(new=())
    run = engine(tmp_path, infinito=infinito, clock=lambda: now["t"], config=conf(observer_threshold=2))
    run.tick()
    infinito.new = [A, B]
    now["t"] = datetime(2026, 11, 12, 11, 0, tzinfo=MADRID)
    assert run.tick().startswith("observer pass")
    assert run.diary.last("observation_set")["pass_"] == "threshold"


# Money

def test_a_call_the_budget_cannot_hold_is_not_made(tmp_path):
    observer = Fake("observer")
    config = conf(budget_eur=[0.000001])
    run = engine(tmp_path, live=True, models={"observer": observer}, config=config)
    run.review()
    skipped = {entry["role"] for entry in run.diary.entries("budget_skip")}
    assert observer.calls == [] and skipped == {"observer", "investigator", "baseline", "supervisor"}


def test_the_supervisors_share_is_held_back_from_its_children(tmp_path):
    config = conf()
    config["prices_usd_per_million"] = {"m-observer": [1.0, 4.0], "m-investigator": [1.0, 4.0],
                                        "m-baseline": [1.0, 4.0], "m-supervisor": [100.0, 400.0]}
    probe = Engine(tmp_path / "probe", config, FakeInfinito(), lambda r, c: Fake(r), live=True)
    inventory = probe.inventory(datetime(2026, 11, 10, tzinfo=MADRID), datetime(2026, 11, 11, tzinfo=MADRID))
    chars = len(inventory["text"]) + len(inventory["reflections"]) + len(inventory["tasks"]) + SUPERVISOR_EXTRA
    share = estimate_eur(config, "m-supervisor", chars, config["roles"]["supervisor"]["max_output"])
    config["budget_eur"] = [share + 0.001]  # room for the supervisor, not for anyone else as well
    supervisor, observer = Fake("supervisor", supervisor_answer()), Fake("observer")
    engine(tmp_path, live=True, models={"supervisor": supervisor, "observer": observer}, config=config).review()
    assert observer.calls == [] and len(supervisor.calls) == 1


def test_a_model_without_a_price_is_never_called(tmp_path):
    config = conf()
    config["prices_usd_per_million"] = {}
    observer = Fake("observer")
    run = engine(tmp_path, live=True, models={"observer": observer}, config=config)
    run.review()
    assert observer.calls == [] and run.diary.last("error")["code"] == "unknown_price"
    with pytest.raises(UnknownPrice):
        estimate_eur(config, "m-observer", 100, 10)


def test_the_estimate_is_never_below_the_charge(tmp_path):
    config = conf()
    assert estimate_eur(config, "m-observer", 3000, 100) >= (1000 * 1.0 + 100 * 4.0) / 1e6


# Guidelines: proposed by the supervisor, applied only with the person's word

def test_a_proposal_waits_for_the_person_and_can_be_revoked(tmp_path):
    proposal = {"target_role": "observer", "guideline": "Señala también los pendientes antiguos.",
                "rationale": "Se le pasan.", "test": "Contar omisiones."}
    observer = Fake("observer")
    models = {"supervisor": Fake("supervisor", supervisor_answer(proposals_=[proposal])), "observer": observer}
    run = engine(tmp_path, live=True, models=models)
    run.review()
    [made] = proposals(run.diary)
    assert made["status"] == "pending" and approved_guidelines(run.diary, "observer") == []
    run.diary.append("policy_decision", proposal=made["id"], decision="approved", actor="owner")
    system = roles.system("observer", approved_guidelines(run.diary, "observer"), [])
    assert "Señala también los pendientes antiguos." in system
    run.diary.append("policy_decision", proposal=made["id"], decision="revoked", actor="owner")
    assert approved_guidelines(run.diary, "observer") == []


def test_unapproved_guidelines_never_reach_a_role(tmp_path):
    proposal = {"target_role": "investigator", "guideline": "PAUTA SIN APROBAR", "rationale": "", "test": ""}
    investigator = Fake("investigator")
    run = engine(tmp_path, live=True, models={"supervisor": Fake("supervisor", supervisor_answer(proposals_=[proposal])),
                                              "investigator": investigator})
    run.review()
    run.review()
    assert all("PAUTA SIN APROBAR" not in system for system, _ in investigator.calls)


# The diary

def test_the_diary_shows_tampering_and_forgets_on_request(tmp_path):
    run = engine(tmp_path)
    run.review()
    assert check(run.diary) == []
    assert run.diary.purge([A]) > 0
    assert check(run.diary) == []  # purged bodies on purpose: the chain is whole
    body = next(p for p in (tmp_path / "bodies").glob("*.json"))
    body.write_text(body.read_text(encoding="utf-8").replace("salt", "sal"), encoding="utf-8")
    assert any("body changed" in p for p in check(run.diary))


def test_no_key_and_no_memory_text_is_written_anywhere(tmp_path, monkeypatch):
    sent = []

    def post(url, headers, body):
        sent.append(headers)
        return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    secret = "sk-test-NEVER-WRITE-THIS"
    models = {role: make({"provider": "openai", "model": f"m-{role}"}, {"OPENAI_API_KEY": secret}, post)
              for role in ("observer", "investigator", "supervisor", "baseline")}
    engine(tmp_path, live=True, models=models).review()
    assert sent and all(h["Authorization"] == f"Bearer {secret}" for h in sent)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert secret not in text
            if path.parent.name in ("bodies",) or path.name == "diary.jsonl":
                assert "Recuerdo completo" not in text  # ids only, never the memory's words


# Providers and parsing

def test_providers_read_usage_and_refuse_without_a_key():
    def anthropic(url, headers, body):
        return {"content": [{"type": "text", "text": '{"a": 1}'}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 3}}

    reply = Anthropic("claude-x", {"ANTHROPIC_API_KEY": "k"}, anthropic).complete("s", "p", 10)
    assert reply.finished and reply.usage.as_dict() == {"input": 7, "output": 3, "thinking": 0}

    bodies = []

    def openai(url, headers, body):
        bodies.append(body)
        return {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 20,
                          "completion_tokens_details": {"reasoning_tokens": 15}}}

    model = make({"provider": "openai", "model": "gpt-6-astra", "reasoning_effort": "medium"},
                 {"OPENAI_API_KEY": "k"}, openai)
    reply = model.complete("s", "p", 10)
    assert not reply.finished and reply.usage.as_dict() == {"input": 9, "output": 5, "thinking": 15}
    assert bodies[0]["reasoning_effort"] == "medium" and bodies[0]["max_completion_tokens"] == 10
    assert "response_format" not in bodies[0]
    waits = []

    def slow(url, headers, body, timeout=None):
        waits.append(timeout)
        return openai(url, headers, body)

    # A model on this computer: its own address and key name, and as long a wait as the role's settings give it.
    local = {"provider": "openai", "model": "qwen", "base_url": "http://localhost:11434/v1", "key_name": "LOCAL_KEY"}
    make({**local, "timeout": 3600}, {"LOCAL_KEY": "k"}, slow).complete("s", "p", 10)
    make(local, {"LOCAL_KEY": "k"}, openai).complete("s", "p", 10)  # no timeout set: the default, not passed
    assert waits == [3600.0]
    with pytest.raises(ProviderError):
        Anthropic("claude-x", {})
    with pytest.raises(ProviderError):
        make({"provider": None, "model": None})


def test_parse_takes_json_in_a_fence_and_refuses_prose():
    assert roles.parse('```json\n{"x": 1}\n```') == {"x": 1}
    assert roles.parse("Claro: {\"x\": 2} listo") == {"x": 2}
    assert roles.parse("no json") is None


def test_the_reflection_keeps_only_what_rests_on_evidence():
    kept, dropped = validate.reflection({"text": "t", "sources": [A, GHOST], "scope": "weird",
                                         "relates_to": [{"id": "deadbeef", "how": "expands"}]}, {A}, {REFLECTION})
    assert kept["sources"] == [A] and kept["scope"] == "project" and kept["relates_to"] is None
    assert len(dropped) == 2


# The person's page: every live review reaches it, and the person decides there

PROPOSAL = {"target_role": "observer", "guideline": "Señala también los pendientes antiguos.",
            "rationale": "Se le pasan.", "test": "Contar omisiones."}


def test_a_live_review_reaches_the_persons_page_whole(tmp_path):
    infinito = FakeInfinito()
    run = engine(tmp_path, live=True, infinito=infinito,
                 models={"supervisor": Fake("supervisor", supervisor_answer(proposals_=[PROPOSAL]))})
    run.review()
    [sent] = infinito.reviews
    assert sent["summary"] == "Un día con avances." and sent["reflection"]["id"] == "abcd1234"
    assert sent["reflection"]["text"] == "Hoy veo un avance real." and sent["reflection"]["model"] == "m-supervisor"
    assert sent["audit"][0]["note"] == "Se le pasó." and sent["hypotheses"][0]["verdict"] == "supported"
    assert [p["guideline"] for p in sent["proposals"]] == [PROPOSAL["guideline"]]
    assert all("salt" not in p for p in sent["proposals"])
    assert sent["proposals"][0]["id"] == "P202611112130-1" and sent["costs"]["cap_eur"] == 0.5
    assert run.diary.last("review_reported")["proposals"] == ["P202611112130-1"]


def test_a_dry_run_sends_nothing_to_the_page(tmp_path):
    infinito = FakeInfinito()
    engine(tmp_path, infinito=infinito).review()
    assert infinito.reviews == [] and not any(tool.startswith("cognition") for tool, _ in infinito.calls)


def test_what_the_person_decides_on_the_page_reaches_the_role(tmp_path):
    now = {"t": datetime(2026, 11, 11, 21, 30, tzinfo=MADRID)}
    infinito, observer = FakeInfinito(), Fake("observer")
    run = engine(tmp_path, live=True, infinito=infinito, clock=lambda: now["t"],
                 models={"supervisor": Fake("supervisor", supervisor_answer(proposals_=[PROPOSAL])),
                         "observer": observer})
    run.tick()
    infinito.decided = [{"id": "P202611112130-1", "status": "approved", "decided_at": "x", "note": "Sí"}]
    now["t"] = datetime(2026, 11, 12, 21, 30, tzinfo=MADRID)
    run.tick()  # brings in the decision first, then reviews with it
    assert proposals(run.diary)[0]["status"] == "approved"
    assert PROPOSAL["guideline"] in observer.calls[-1][0] and PROPOSAL["guideline"] not in observer.calls[0][0]
    assert run.diary.last("policy_decision")["actor"] == "owner (web)"
    infinito.decided[0]["status"] = "revoked"
    assert run.sync() == 1 and approved_guidelines(run.diary, "observer") == []


def test_a_review_the_server_could_not_take_is_sent_again(tmp_path):
    now = {"t": datetime(2026, 11, 11, 21, 30, tzinfo=MADRID)}
    infinito = FakeInfinito(engine_tools=False)  # a server from before these tools
    run = engine(tmp_path, live=True, infinito=infinito, clock=lambda: now["t"])
    run.tick()
    assert infinito.reviews == [] and run.diary.last("error")["where"] == "report"
    infinito.engine_tools = True
    now["t"] = datetime(2026, 11, 11, 22, 30, tzinfo=MADRID)
    run.tick()
    assert len(infinito.reviews) == 1 and run.publish_unreported() == 0  # sent once, never twice


def test_the_reflection_does_not_rest_on_what_is_still_pending(tmp_path):
    infinito = FakeInfinito(pending={B})
    answer = supervisor_answer(sources=(A, B))
    engine(tmp_path, live=True, infinito=infinito, models={"supervisor": Fake("supervisor", answer)}).review()
    assert infinito.added[0]["sources"] == [A]  # closing B later will not delete it

    only_pending = FakeInfinito(pending={A})
    engine(tmp_path / "2", live=True, infinito=only_pending,
           models={"supervisor": Fake("supervisor", supervisor_answer(sources=(A,)))}).review()
    assert only_pending.added[0]["sources"] == [A]  # nothing else to rest on: kept, and the report says so


def test_the_notification_opens_the_page_and_cannot_be_broken_by_its_words():
    xml = _toast_xml('Motor <"cognitivo">', "Tres pautas & más", "https://x.test/memory?view=cognition&a=1", "Leer")
    assert 'launch="https://x.test/memory?view=cognition&amp;a=1"' in xml
    assert "&lt;&quot;cognitivo&quot;&gt;" in xml or "&lt;\"cognitivo\"&gt;" in xml
    assert "Tres pautas &amp; más" in xml


# The night hours: the review and a study of older memories, only inside them

def night_engine(tmp_path, now, *, minutes_per_call=30, infinito=None, **extra):
    """A live engine with night hours 4 to 8, whose every model call takes minutes_per_call of the clock."""
    chosen, systems = [], []

    def answer(system, prompt):
        systems.append(system)
        now["t"] += timedelta(minutes=minutes_per_call)
        if "cierras tu REPASO NOCTURNO" in system:
            return json.dumps({"reflection": {"text": "Esta noche entendí algo.", "sources": [OLD, GHOST],
                                              "scope": "self", "advice": "Repasar más despacio."},
                               "summary_for_owner": "Repasé lo antiguo."})
        if "REPASO NOCTURNO" in system:
            return json.dumps({"findings": [
                {"id": "F1", "kind": "pattern", "memory_ids": [OLD], "note": "Se repite."},
                {"id": "F2", "kind": "gap", "memory_ids": [GHOST], "note": "Cita lo que no vio."}]})
        return supervisor_answer()(system, prompt)

    def make_model(role, settings):
        chosen.append((role, settings.get("timeout")))
        return Fake(role, answer if role == "supervisor" else None)

    run = Engine(tmp_path, conf(night_hours=[4, 8], **extra), infinito or FakeInfinito(), make_model, live=True,
                 clock=lambda: now["t"])
    return run, chosen, systems


def test_outside_the_night_hours_no_model_is_called(tmp_path):
    now = {"t": datetime(2026, 11, 16, 21, 30, tzinfo=MADRID)}
    run, chosen, _ = night_engine(tmp_path, now)
    assert run.tick().startswith("outside the night hours")
    now["t"] = datetime(2026, 11, 17, 8, 5, tzinfo=MADRID)  # the hours end at 8 sharp
    assert run.tick().startswith("outside the night hours")
    assert chosen == [] and list(run.diary.entries("call")) == []


def test_in_the_night_hours_it_reviews_then_studies_older_memories_until_they_end(tmp_path):
    now = {"t": datetime(2026, 11, 17, 4, 5, tzinfo=MADRID)}
    infinito = FakeInfinito()
    run, chosen, systems = night_engine(tmp_path, now, minutes_per_call=20, infinito=infinito, study_batch_chars=120)
    said = run.tick()
    assert said.startswith("review") and "night study n20261117" in said
    assert now["t"] <= datetime(2026, 11, 17, 8, 0, tzinfo=MADRID)  # it stopped inside the hours
    passes = list(run.diary.entries("study_pass"))
    assert len(passes) >= 2 and passes[0]["ids"] == [OLD]  # oldest first, a batch at a time
    assert passes[1]["ids"] != passes[0]["ids"]  # and on from where the last pass stopped
    body = run.diary.body(passes[0])
    assert [f["id"] for f in body["findings"]] == ["F1"]  # the referee set aside the finding citing a ghost
    assert body["set_aside"][0]["rejected"] == "NOT_IN_EVIDENCE"
    study_calls = [e for e in run.diary.entries("call") if e.get("task")]
    assert {e["task"] for e in study_calls} == {"study", "study_close"}
    assert all(e["role"] == "supervisor" and e["guidelines"] == [] for e in study_calls)
    end = run.diary.last("study_end")
    assert end["run"] == "n20261117" and end["reflection"] == "abcd1234"
    night = infinito.added[-1]  # the night's reflection, resting only on memories its findings cited
    assert night["reflection"] == "Esta noche entendí algo." and night["sources"] == [OLD]
    assert "Se repite." in (tmp_path / "reports" / "2026-11-17-noche.md").read_text(encoding="utf-8")
    assert all(wait is not None and wait <= 4 * 3600 for _, wait in chosen)  # no call may outlast the hours
    assert check(run.diary) == []
    # Later the same night: neither a second review nor a second study
    now["t"] = datetime(2026, 11, 17, 7, 50, tzinfo=MADRID)
    calls = len(list(run.diary.entries("call")))
    assert run.tick() == "night study: done for tonight"
    assert len(list(run.diary.entries("call"))) == calls


def test_the_next_night_goes_on_and_starts_a_new_round_once_all_are_studied(tmp_path):
    now = {"t": datetime(2026, 11, 17, 6, 0, tzinfo=MADRID)}
    infinito = FakeInfinito(new=())  # nothing new: no review calls, only the study
    run, _, _ = night_engine(tmp_path, now, infinito=infinito, study_batch_chars=10 ** 6)
    run.tick()
    first = list(run.diary.entries("study_pass"))
    assert [e["round"] for e in first][0] == 1 and first[0]["ids"] == [OLD]
    assert any(e["round"] == 2 for e in first) or len(first) == 1
    now["t"] = datetime(2026, 11, 18, 4, 5, tzinfo=MADRID)
    run.tick()
    assert run.diary.last("study_pass")["run"] == "n20261118"
    assert run.diary.last("study_pass")["round"] >= 2


def test_a_long_night_closes_on_what_fits_and_tries_once_more_on_half(tmp_path):
    now = {"t": datetime(2026, 11, 18, 4, 5, tzinfo=MADRID)}
    closes = []

    def answer(system, prompt):
        now["t"] += timedelta(minutes=5)
        if "cierras tu REPASO NOCTURNO" in system:
            closes.append(prompt)
            if len(closes) == 1:
                return "the model lost its way"  # not understood: tried again on half the findings
            return json.dumps({"reflection": {"text": "Lo largo cansa.", "sources": [OLD], "scope": "self"},
                               "summary_for_owner": "Cerré con la mitad."})
        if "REPASO NOCTURNO" in system:  # many long findings each pass
            return json.dumps({"findings": [{"id": f"F{n}", "kind": "pattern", "memory_ids": [OLD],
                                             "note": "Se repite. " * 60} for n in range(20)]})
        return supervisor_answer()(system, prompt)

    infinito = FakeInfinito(new=())
    run = Engine(tmp_path, conf(night_hours=[4, 8], study_close_chars=20000, study_batch_chars=10 ** 6), infinito,
                 lambda role, settings: Fake(role, answer if role == "supervisor" else None), live=True,
                 clock=lambda: now["t"])
    run.tick()
    assert len(closes) == 2
    first, second = (p.split("Tus reflexiones recientes")[0] for p in closes)
    assert len(first) < 20000 + 1000 and len(second) < 10000 + 1000  # the findings were cut to what fits
    assert "más hallazgos de los que caben" in first
    lines = [line for line in first.splitlines() if line.startswith("{")]
    assert lines and all(json.loads(line)["memory_ids"] == [OLD] for line in lines)  # one whole finding a line
    assert run.diary.last("study_end")["reflection"] == "abcd1234"
    assert infinito.added[-1]["reflection"] == "Lo largo cansa."


def test_a_fast_model_reads_each_memory_at_most_once_a_night_when_asked(tmp_path):
    now = {"t": datetime(2026, 11, 18, 4, 5, tzinfo=MADRID)}
    infinito = FakeInfinito()
    every = 1 + len(infinito.new)  # what list_memories shows
    run, _, _ = night_engine(tmp_path, now, minutes_per_call=1, infinito=infinito, study_batch_chars=120,
                             study_rounds_per_night=1)
    run.tick()
    passes = [e for e in run.diary.entries("study_pass") if e["run"] == "n20261118"]
    read = sum(len(e["ids"]) for e in passes)
    assert every <= read < every + len(passes[-1]["ids"])  # one round's worth, then the close
    assert now["t"] < datetime(2026, 11, 18, 5, 0, tzinfo=MADRID)  # it did not keep going until 8
    assert run.diary.last("study_end")["run"] == "n20261118"


def test_a_dry_run_does_not_study(tmp_path):
    now = {"t": datetime(2026, 11, 17, 4, 5, tzinfo=MADRID)}
    run = engine(tmp_path, clock=lambda: now["t"], config=conf(night_hours=[4, 8]))
    assert run.tick().endswith("night study: only when authorized")
    assert list(run.diary.entries("study_pass")) == []


# What fits in a role's input: the day first, then the task queue, then the oldest reflections give way

class CrowdedInfinito(FakeInfinito):
    """A server whose last weeks of reflections and whose task queue are long: with the day, they no longer fit."""

    def __init__(self, reflections=40, **kwargs):
        super().__init__(**kwargs)
        self.count = reflections

    def call(self, tool, **arguments):
        if tool == "reflection_list":
            self.calls.append((tool, arguments))
            entries = [f'[{n:08x}] (2026-11-{1 + n % 20:02d}, self, historical, by: m) "Reflexión número {n}. '
                       + "Larga. " * 150 + f'"\n    Rests on memories: {OLD}' for n in range(self.count)]
            return "Your own reflections, oldest first.\n" + "\n".join(entries)
        if tool == "task_list":
            self.calls.append((tool, arguments))
            return "4 tasks, oldest first.\n" + "\n".join(f"[t{n}] (approved) " + "Instrucciones largas. " * 200
                                                         for n in range(4))
        return super().call(tool, **arguments)


def limited(chars, **extra):
    config = conf(**extra)
    config["roles"]["supervisor"]["max_input_chars"] = chars
    return config


def test_the_day_comes_first_and_the_oldest_reflections_give_way(tmp_path):
    supervisor = Fake("supervisor", supervisor_answer())
    run = engine(tmp_path, live=True, infinito=CrowdedInfinito(), config=limited(40000),
                 models={"supervisor": supervisor})
    run.review()
    _, prompt = supervisor.calls[0]
    assert len(prompt) <= 40000
    assert all(f"Recuerdo completo {m[:4]}." in prompt for m in (A, B, C))  # the whole day
    assert "Inventario íntegro del día (3 recuerdos)" in prompt
    assert "Reflexión número 39." in prompt and "Reflexión número 0." not in prompt  # the newest stay
    assert "reflexiones anteriores no caben en la entrada" in prompt
    assert "Instrucciones largas." in prompt  # the task queue came before the old reflections
    budget = run.diary.last("input_budget")
    shown, had = budget["blocks"]["inventory"]
    assert shown == had and budget["read"] == budget["of"] == 3
    assert budget["blocks"]["reflections"][0] < budget["blocks"]["reflections"][1]
    cover = run.diary.last("review_end")["coverage"]
    assert cover["read_by"]["supervisor"] == 3 and cover["complete"]
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "supervisor 3/3" in report and "se acortaron sus reflexiones anteriores" in report


def test_when_not_even_the_day_fits_the_report_says_how_much_was_read(tmp_path):
    supervisor = Fake("supervisor", supervisor_answer())
    run = engine(tmp_path, live=True, infinito=CrowdedInfinito(), config=limited(6500),
                 models={"supervisor": supervisor})
    run.review()
    _, prompt = supervisor.calls[0]
    assert "Inventario del día, cortado: caben enteros 0 de 3" in prompt
    assert all(f"Recuerdo completo {m[:4]}." not in prompt for m in (B, C))  # A comes only in a check's find
    cover = run.diary.last("review_end")["coverage"]
    assert cover["read_by"] == {"observer": 3, "investigator": 3, "baseline": 3, "supervisor": 0}
    assert "the supervisor read 0 of 3 memories of the day whole" in cover["limits"] and not cover["complete"]
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "supervisor 0/3" in report
    assert run.payload(run.diary.last("review_end")["run"])["coverage"]["read"] == 0  # what the page shows


def test_each_reflection_goes_in_once(tmp_path):
    supervisor = Fake("supervisor", supervisor_answer())
    engine(tmp_path, live=True, models={"supervisor": supervisor}).review()
    _, prompt = supervisor.calls[0]
    assert prompt.count(f"[{REFLECTION}]") == 1  # in the listing and in reflection_context, but shown once
    assert "How to write a reflection" not in prompt


def test_the_newest_reflections_are_kept_when_room_is_short():
    listing = "Head.\n" + "\n".join(f"[{n:08x}] (2026-11-1{n}, self) \"R{n}.\"\n    Rests on memories: x"
                                    for n in range(5))
    kept = cycle_latest(listing, 130)
    assert kept.startswith("Head.") and "R4." in kept and "R0." not in kept and "no caben" in kept
    assert len(kept) <= 130
    assert cycle_latest(listing, 10 ** 6) == listing


def cycle_latest(text, room):
    from cognition.cycle import _latest_reflections
    return _latest_reflections(text, room)


def test_the_night_close_reads_its_findings_before_old_reflections(tmp_path):
    now = {"t": datetime(2026, 11, 18, 4, 5, tzinfo=MADRID)}
    run, _, _ = night_engine(tmp_path, now, infinito=CrowdedInfinito(new=()), study_batch_chars=10 ** 6)
    run.config["roles"]["supervisor"]["max_input_chars"] = 20000
    run.tick()
    budget = next(e for e in run.diary.entries("input_budget") if e.get("task") == "study_close")
    assert budget["blocks"]["findings"][0] == budget["blocks"]["findings"][1]  # every finding whole
    assert budget["blocks"]["reflections"][0] < budget["blocks"]["reflections"][1]
    assert run.diary.last("study_end")["reflection"] == "abcd1234"


# Observations are pointers, not evidence

def test_a_hypothesis_that_points_at_an_observation_keeps_its_memories(tmp_path):
    def investigator(system, prompt):
        return json.dumps({"hypotheses": [
            {"id": "H1", "statement": "Un recuerdo y una observación.", "evidence_ids": [A, "O1"],
             "falsifier": "-", "check_query": ""},
            {"id": "H2", "statement": "Solo una observación.", "evidence_ids": ["O1"], "falsifier": "-",
             "check_query": ""},
            {"id": "H3", "statement": "Una observación que no hubo.", "evidence_ids": [A, "O9"], "falsifier": "-",
             "check_query": ""}]})
    model = Fake("investigator", investigator)
    run = engine(tmp_path, live=True, models={"investigator": model,
                                              "supervisor": Fake("supervisor", supervisor_answer())})
    run.review()
    assert "observation_ids" in model.calls[0][0]  # it is told where an observation goes
    body = run.diary.body(next(e for e in run.diary.entries("hypothesis_set") if e["arm"] == "hierarchy"))
    [kept] = body["hypotheses"]
    assert kept["id"] == "H1" and kept["evidence_ids"] == [A] and kept["observation_ids"] == ["O1"]
    assert {h["id"]: h["unknown_ids"] for h in body["set_aside"]} == {"H2": ["(none cited)"], "H3": ["O9"]}
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "observaciones O1" in report


def test_the_referee_checks_observation_pointers_too():
    found = [{"id": "H1", "evidence_ids": [A], "observation_ids": ["O2"]}]
    kept, aside = validate.hypotheses(found, {A}, {"O1"})
    assert kept == [] and aside[0]["unknown_ids"] == ["O2"]
    kept, aside = validate.hypotheses(found, {A}, {"O1", "O2"})
    assert kept[0]["observation_ids"] == ["O2"] and aside == []
    kept, aside = validate.hypotheses([{"id": "H1", "evidence_ids": [GHOST, "O1"]}], {A}, {"O1"})
    assert kept == [] and aside[0]["unknown_ids"] == [GHOST]  # an unknown memory still sinks it


class BigDayInfinito(CrowdedInfinito):
    """A day whose memories alone are longer than the supervisor's whole input."""

    def call(self, tool, **arguments):
        if tool == "list_memories":
            self.calls.append((tool, arguments))
            every = [OLD] + self.new
            return "\n".join([f"{len(every)} memories, oldest first:"]
                             + [f'[{m}] (2026-11-11, decision, INFINITO) "Recuerdo completo {m[:4]}. '
                                + "Mucho texto. " * 2000 + '"' for m in every])
        return super().call(tool, **arguments)


def test_on_a_huge_day_the_newest_reflections_keep_their_reserve(tmp_path):
    from cognition.cycle import REFLECTIONS_RESERVE

    supervisor = Fake("supervisor", supervisor_answer())
    run = engine(tmp_path, live=True, infinito=BigDayInfinito(), config=limited(60000),
                 models={"supervisor": supervisor})
    run.review()
    _, prompt = supervisor.calls[0]
    budget = run.diary.last("input_budget")
    assert 0 < budget["read"] < 3  # the day did not fit whole, yet it took most of the room
    assert "Reflexión número 39." in prompt  # the newest reflection and the person's comments kept their room
    # At least its reserve (less what a whole reflection does not fit in), plus what the day's last line left over.
    assert budget["blocks"]["reflections"][0] >= REFLECTIONS_RESERVE - 2000


# A day the supervisor could not judge (24 to 27/11/2026: answers cut at the output limit, then no quota left) is
# read again, and the person is told why

class Refused:
    """A model its provider turns away, as qwen4-max once its free quota ran out on 25/11/2026."""

    def __init__(self):
        self.calls = 0

    def complete(self, system, prompt, max_output):
        self.calls += 1
        raise ProviderError("http_403", "insufficient_quota")


class CutShort:
    """A model that spends its whole output allowance thinking and answers nothing."""

    def complete(self, system, prompt, max_output):
        return Reply("", Usage(100, 0, max_output), finished=False)


def test_an_http_error_keeps_the_providers_code_never_its_message(monkeypatch):
    import io
    import urllib.error

    from cognition import providers

    def refusing(body):
        class Opener:
            def open(self, request, timeout=None):
                raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(body))
        return lambda *handlers: Opener()

    for body, detail in [(b'{"error": {"code": "insufficient_quota", "message": "lo que enviaste: secreto"}}',
                          "insufficient_quota"),
                         (b'{"type": "error", "error": {"type": "rate_limit_error", "message": "secreto"}}',
                          "rate_limit_error"),
                         (b'{"error": {"code": "una frase con lo que se envio"}}', None),
                         (b'{"error": "secreto en texto"}', None), (b"<html>secreto</html>", None)]:
        monkeypatch.setattr(providers.urllib.request, "build_opener", refusing(body))
        with pytest.raises(ProviderError) as raised:
            providers.post_json("https://x.test/v1/chat/completions", {}, {"model": "m"})
        assert str(raised.value) == "http_403" and raised.value.detail == detail
        assert "secreto" not in repr(vars(raised.value))


def test_a_day_the_supervisor_could_not_judge_is_read_again_and_the_person_told(tmp_path, monkeypatch):
    from cognition import notify

    told = []
    monkeypatch.setattr(notify, "review_waiting", lambda server, proposals, reflection, problem=None:
                        told.append(notify.review_text(proposals, reflection, problem)))
    now = {"t": datetime(2026, 11, 25, 21, 30, tzinfo=MADRID)}
    first, refused = now["t"], Refused()
    run = engine(tmp_path, live=True, clock=lambda: now["t"], config=conf(notify=True),
                 models={"supervisor": refused})
    said = run.review()
    assert refused.calls == 1 and "did not judge it (http_403 insufficient_quota)" in said
    assert run.diary.last("review_end")["judged"] is False
    assert run.diary.last("error")["detail"] == "insufficient_quota"
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "**El supervisor no pudo revisar el día: http_403 insufficient_quota.**" in report
    assert "- supervisor: error http_403 (insufficient_quota)" in report
    assert told == ["El supervisor no pudo revisar el día (http_403 insufficient_quota). "
                    "La próxima revisión volverá a leerlo."]
    assert not run.review_due(now["t"] + timedelta(hours=1))  # not again the same day

    now["t"] = datetime(2026, 11, 26, 21, 30, tzinfo=MADRID)
    assert run._since(now["t"]) == first - timedelta(days=1)  # from where it started reading, not where it ended
    run.make_model = lambda role, chosen: Fake(role)  # the quota is back
    assert "did not judge" not in run.review()
    judged = run.diary.last("review_end")
    assert judged["judged"] is True and told[-1] == "El supervisor ha dejado su reflexión."
    now["t"] = datetime(2026, 11, 27, 21, 30, tzinfo=MADRID)
    assert run._since(now["t"]) == datetime.fromisoformat(judged["at"])  # judged: the next one goes on from there


def test_an_answer_cut_at_the_output_limit_leaves_the_day_unjudged(tmp_path):
    run = engine(tmp_path, live=True, models={"supervisor": CutShort()})
    assert "se cortó en el tope de salida" in run.review()
    assert run.diary.last("review_end")["judged"] is False
    report = next((tmp_path / "reports").glob("*.md")).read_text(encoding="utf-8")
    assert "respuesta no utilizable (se cortó en el tope de salida, razonamiento incluido)" in report


def test_reviews_from_before_the_judged_field_count_by_their_supervisor_review(tmp_path):
    now = datetime(2026, 11, 27, 21, 30, tzinfo=MADRID)
    run = engine(tmp_path, live=True, clock=lambda: now)
    run.diary.append("review_end", run="r202611230400", outcome="reviewed", live=True, at="2026-11-23T03:08:08+00:00")
    for day in ("24", "25"):  # as the diary holds them: understood false, and a review_end with no judged field
        at = f"2026-11-{day}T03:08:55+00:00"
        run.diary.append("supervisor_review", run=f"r202611{day}0400", understood=False, at=at)
        run.diary.append("review_end", run=f"r202611{day}0400", outcome="reviewed", live=True, at=at)
    assert run._since(now) == datetime(2026, 11, 23, 3, 8, 8, tzinfo=timezone.utc)
    assert run.supervisor_problem("r202611240400") == "no dio una respuesta utilizable"
    assert run.supervisor_problem("r202611230400") is None
    later = datetime(2026, 12, 10, 4, 0, tzinfo=MADRID)
    assert run._since(later) == datetime(2026, 11, 23, 3, 8, 8, tzinfo=timezone.utc)  # no expiry


def test_a_night_whose_supervisor_is_refused_says_why(tmp_path):
    now = {"t": datetime(2026, 11, 26, 4, 5, tzinfo=MADRID)}
    run = Engine(tmp_path, conf(night_hours=[4, 8]), FakeInfinito(),
                 lambda role, chosen: Refused() if role == "supervisor" else Fake(role), live=True,
                 clock=lambda: now["t"])
    said = run.tick()
    assert "did not judge it (http_403 insufficient_quota)" in said and "night study n20261126: 0 passes" in said
    night = (tmp_path / "reports" / "2026-11-26-noche.md").read_text(encoding="utf-8")
    assert "## Errores" in night and "- study: error http_403 (insufficient_quota)" in night


def test_the_notification_says_when_the_supervisor_could_not_judge():
    from cognition.notify import review_text

    assert review_text(0, False, "http_403 insufficient_quota") == (
        "El supervisor no pudo revisar el día (http_403 insufficient_quota). La próxima revisión volverá a leerlo.")
    assert review_text(0, False) == "El supervisor ha terminado la revisión del día."
    assert review_text(2, True) == "El supervisor ha dejado su reflexión y propone 2 pautas que esperan tu decisión."


def test_first_interrupted_review_retains_its_original_start_after_restart(tmp_path):
    now = datetime(2026, 11, 27, 4, 0, tzinfo=MADRID)
    run = engine(tmp_path, live=True, clock=lambda: now)
    start = now - timedelta(days=1)
    run.diary.append("review_start", run="r202611270400", live=True, since=start.isoformat())
    later = now + timedelta(days=30)
    restarted = engine(tmp_path, live=True, clock=lambda: later)
    assert restarted._since(later) == start
    assert engine(tmp_path, live=False, clock=lambda: later)._since(later) == later - timedelta(days=1)


def test_partial_review_progress_survives_restart_and_keeps_the_unread_ids(tmp_path):
    now = datetime(2026, 11, 27, 4, 0, tzinfo=MADRID)
    initial = now - timedelta(days=1)
    infinito = BigDayInfinito()
    run = engine(tmp_path, live=True, clock=lambda: now, infinito=infinito, config=limited(60000))
    run.review()
    end = run.diary.last("review_end")
    assert end["judged"] and not end["complete"]
    read_ids = set(end["ids"])
    assert 0 < len(read_ids) < 3
    assert run._since(now + timedelta(days=10)) == initial

    later = now + timedelta(days=10)
    restarted = engine(tmp_path, live=True, clock=lambda: later, infinito=infinito, config=limited(200000))
    assert restarted._backlog_progress() == read_ids
    restarted.review()
    last = restarted.diary.last("review_end")
    assert last["complete"] and last["judged"]
    assert set(last["ids"]) == {A, B, C} - read_ids
    assert restarted._backlog_progress() == set()
    assert restarted._since(later) == later


def test_incomplete_inventory_cannot_move_checkpoint_even_if_no_ids_arrive(tmp_path):
    class Incomplete(FakeInfinito):
        def call(self, tool, **arguments):
            if tool == "reflection_context":
                return "Memories saved since 2026-11-10, oldest first (2)."
            if tool == "list_memories":
                return "0 memories, oldest first:"
            return super().call(tool, **arguments)

    now = datetime(2026, 11, 27, 4, 0, tzinfo=MADRID)
    run = engine(tmp_path, live=True, clock=lambda: now, infinito=Incomplete())
    assert "checkpoint retained" in run.review()
    assert run.diary.last("review_end")["complete"] is False
    assert run._since(now + timedelta(days=10)) == now - timedelta(days=1)


def test_completed_review_checkpoints_inventory_start_not_inference_end(tmp_path):
    from cognition.cycle import _cut_lines, _read

    start = datetime(2026, 11, 27, 4, 0, tzinfo=MADRID)
    now = {"t": start}

    def answer(system, prompt):
        now["t"] += timedelta(minutes=25)
        return supervisor_answer()(system, prompt)

    run = engine(tmp_path, live=True, clock=lambda: now["t"], models={"supervisor": Fake("supervisor", answer)})
    run.review()
    assert run.diary.last("review_end")["complete"]
    assert run._since(now["t"]) == start
    # A long first line must not be mistaken for a completely read memory just because its ID fits.
    line = f"[{A}] " + "x" * 500
    assert _read([A], _cut_lines(line, 100)) == 0


# Opt-in user profiles: real policy checks, no provider network calls.

def _remote_route(**overrides):
    return {"provider": "openai", "model": "remote-model", "base_url": "https://example.test/v1",
            "key_name": "TEST_API_KEY", "price_in": 0, "price_out": 0, "free_only": True,
            "max_input_chars": 110000, "max_output": 12000, **overrides}


def test_profile_blocks_unapproved_cloud_and_paid_free_routes():
    from cognition import profiles

    profile = profiles.example()
    profile["routes"]["observer"].append(_remote_route())
    with pytest.raises(ValueError, match="execution mode"):
        profiles.validate(profile)
    profile["mode"] = "hybrid"
    profile["routes"]["observer"][1]["price_out"] = 1
    with pytest.raises(ValueError, match="zero price"):
        profiles.validate(profile)
    profile["routes"]["observer"][1]["price_out"] = 0
    profile["routes"]["observer"][1]["free_only"] = False
    with pytest.raises(ValueError, match="free_only"):
        profiles.validate(profile)
    profile["routes"]["observer"][1]["free_only"] = True
    assert profiles.validate(profile) == profile
    profile["payment"] = "managed"
    with pytest.raises(ValueError, match="not available"):
        profiles.validate(profile)


def test_profile_local_endpoint_cannot_use_remote_http_or_embed_credentials():
    from cognition import profiles

    for url in ("http://example.test/v1", "http://localhost.evil.test/v1",
                "http://name:secret@127.0.0.1:11434/v1", "http://127.0.0.1/v1?key=x"):
        profile = profiles.example()
        profile["routes"]["observer"][0]["base_url"] = url
        with pytest.raises(ValueError):
            profiles.validate(profile)
    profile = profiles.example()
    profile["routes"]["observer"][0]["api_key"] = "never store a key here"
    with pytest.raises(ValueError):
        profiles.validate(profile)


def test_profile_common_context_and_explicit_fallback_after_quota(tmp_path):
    from cognition import profiles

    profile = profiles.example()
    profile["mode"], profile["fallback"] = "hybrid", True
    profile["routes"]["supervisor"].insert(0, _remote_route(max_input_chars=90000, max_output=8000))
    attempted = []
    infinito = FakeInfinito()

    def choose(role, route):
        attempted.append((role, route["model"], route["max_output"]))
        if route["model"] == "remote-model":
            return Refused()
        return Fake(role)

    run = Engine(tmp_path, conf(execution_profile=profile), infinito, choose, live=True,
                 clock=lambda: datetime(2026, 11, 29, 4, 0, tzinfo=MADRID))
    assert run.config["roles"]["supervisor"]["max_input_chars"] == 90000
    run.review()
    assert [entry for entry in attempted if entry[0] == "supervisor"] == [
        ("supervisor", "remote-model", 8000), ("supervisor", "qwen3.8-motor", 8000)]
    assert run.diary.last("review_end")["judged"] is True
    assert run.diary.last("call", role="supervisor")["route_index"] == 1
    assert infinito.added[0]["model"] == "qwen3.8-motor"
    assert run.ledger.spent(date(2026, 11, 29)) == 0


def test_profile_never_retries_ambiguous_billed_response_or_disabled_fallback(tmp_path):
    from cognition import profiles

    for index, (fallback, error) in enumerate(((True, "transport_error"), (False, "http_429"))):
        profile = profiles.example()
        profile["mode"], profile["fallback"] = "hybrid", fallback
        profile["routes"]["supervisor"].insert(0, _remote_route())
        tried = []

        def choose(role, route):
            tried.append(route["model"])
            raise ProviderError(error)

        run = Engine(tmp_path / str(index), conf(execution_profile=profile), FakeInfinito(), choose,
                     live=True, clock=lambda: datetime(2026, 11, 29, 4, 0, tzinfo=MADRID))
        assert run.ask("r", "supervisor", "test") is None
        assert tried == ["remote-model"]


def test_profile_monthly_budget_is_cumulative_and_resets_next_month(tmp_path):
    from cognition import profiles

    profile = profiles.example()
    profile.update(mode="cloud", payment="byok", monthly_limit_eur=0.5)
    profile["routes"] = {role: [_remote_route(price_in=10, price_out=10, free_only=False)]
                         for role in profiles.ROLES}
    cfg = conf(execution_profile=profile)
    ledger = Ledger(tmp_path, cfg)
    ledger.charge(date(2026, 11, 28), 0.49)
    assert ledger.remaining(date(2026, 11, 29)) == pytest.approx(0.01)
    assert ledger.remaining(date(2026, 12, 1)) == pytest.approx(0.5)
    tried = []
    run = Engine(tmp_path, cfg, FakeInfinito(), lambda *args: tried.append(args),
                 live=True, clock=lambda: datetime(2026, 11, 29, 4, 0, tzinfo=MADRID))
    assert run.ask("r", "supervisor", "test") is None
    assert tried == [] and run.diary.last("budget_skip") is not None


def test_local_profile_uses_no_default_cloud_key():
    from cognition import profiles

    route = profiles.example()["routes"]["observer"][0]
    model = make(route, {"OPENAI_API_KEY": "cloud-secret"})
    assert model.key == "local"


def test_daily_profile_does_not_watch_between_reviews(tmp_path):
    from cognition import profiles

    now = {"t": datetime(2026, 11, 29, 4, 0, tzinfo=MADRID)}
    infinito = FakeInfinito(new=())
    run = engine(tmp_path, infinito=infinito, clock=lambda: now["t"],
                 config=conf(execution_profile=profiles.example()))
    run.tick()
    now["t"] += timedelta(hours=1)
    assert run.tick() == "nothing due: daily review profile"


def test_profile_settings_change_revokes_authorization_and_preserves_legacy(tmp_path, monkeypatch):
    from cognition import profiles
    from cognition.__main__ import main

    monkeypatch.setenv("INFINITO_COGNITION_HOME", str(tmp_path))
    settings.save_overrides(tmp_path, {"live_authorized": True, "roles": {"observer": {"model": "legacy"}}})
    file = tmp_path / "profile.json"
    file.write_text(json.dumps(profiles.example()), encoding="utf-8")
    assert main(["profile", "apply", str(file)]) == 0
    saved = settings.load(tmp_path)
    assert saved["execution_profile"]["mode"] == "local"
    assert saved["live_authorized"] is False
    assert saved["roles"]["observer"]["model"] == "legacy"
    assert main(["authorize"]) == 0
    assert settings.load(tmp_path)["live_authorized"] is True
    assert main(["profile", "clear"]) == 0
    assert settings.load(tmp_path)["execution_profile"] is None
    assert settings.load(tmp_path)["live_authorized"] is False


def test_profile_authorization_is_bound_to_exact_configuration(tmp_path, monkeypatch):
    from cognition import profiles
    from cognition.__main__ import main, _engine

    monkeypatch.setenv("INFINITO_COGNITION_HOME", str(tmp_path))
    file = tmp_path / "profile.json"
    file.write_text(json.dumps(profiles.example()), encoding="utf-8")
    assert main(["profile", "apply", str(file)]) == 0
    assert main(["authorize"]) == 0
    saved = settings.load(tmp_path)
    assert profiles.authorized(saved)
    assert _engine(tmp_path, saved).live

    changed = json.loads(json.dumps(saved["execution_profile"]))
    changed["routes"]["supervisor"][0]["model"] = "different-model"
    settings.save_override(tmp_path, "execution_profile", changed)
    assert not profiles.authorized(settings.load(tmp_path))
    assert not _engine(tmp_path, settings.load(tmp_path)).live
    assert main(["authorize"]) == 0
    assert profiles.authorized(settings.load(tmp_path))
    settings.save_override(tmp_path, "budget_eur_after", 5.0)
    assert not profiles.authorized(settings.load(tmp_path))
    settings.save_override(tmp_path, "execution_profile", None)
    assert not profiles.authorized(settings.load(tmp_path))


def test_stale_runner_does_not_execute_after_profile_change(tmp_path, monkeypatch):
    from cognition import profiles
    from cognition.__main__ import main, _engine

    monkeypatch.setenv("INFINITO_COGNITION_HOME", str(tmp_path))
    file = tmp_path / "profile.json"
    file.write_text(json.dumps(profiles.example()), encoding="utf-8")
    assert main(["profile", "apply", str(file)]) == 0
    assert main(["authorize"]) == 0
    stale = _engine(tmp_path, settings.load(tmp_path))
    assert main(["profile", "clear"]) == 0
    assert stale.tick() == "configuration changed before execution: retry on next tick"
    assert stale.diary.last("review_start") is None
    assert not (tmp_path / "run.lock").exists()


def test_deauthorize_is_saved_at_once_even_while_a_run_holds_the_lock(tmp_path, monkeypatch, capsys):
    from cognition import profiles
    from cognition.__main__ import main, _engine
    from cognition.cycle import REVOKED

    monkeypatch.setenv("INFINITO_COGNITION_HOME", str(tmp_path))
    file = tmp_path / "profile.json"
    file.write_text(json.dumps(profiles.example()), encoding="utf-8")
    assert main(["profile", "apply", str(file)]) == 0
    assert main(["authorize"]) == 0
    running = _engine(tmp_path, settings.load(tmp_path))
    with running.lock():  # a review or the night study
        capsys.readouterr()
        assert main(["deauthorize"]) == 0
        assert "se detendrá antes de su próxima llamada" in capsys.readouterr().out
        assert not profiles.authorized(settings.load(tmp_path)) and (tmp_path / REVOKED).exists()
        assert running.stop_reason() == "settings changed"
        assert main(["authorize"]) == 2  # granting waits for the run, and says why
        assert "hay otra ejecución en marcha" in capsys.readouterr().out
    later = _engine(tmp_path, settings.load(tmp_path))
    with later.lock():
        pass
    revoked = Diary(tmp_path).last("spend_authorization")
    assert revoked["granted"] is False and revoked["recorded_late"] is True and not (tmp_path / REVOKED).exists()
    assert check(Diary(tmp_path)) == []
    assert not profiles.authorized(settings.load(tmp_path))


def test_a_live_run_stops_before_its_next_call_when_paused_or_revoked(tmp_path):
    cfg = conf(live_authorized=True)
    settings.save_overrides(tmp_path, cfg)
    saved = settings.load(tmp_path)
    calls = []

    class Counting(Fake):
        def complete(self, system, prompt, max_output):
            calls.append(prompt)
            return super().complete(system, prompt, max_output)

    run = Engine(tmp_path, saved, FakeInfinito(), lambda role, chosen: Counting(role), live=True,
                 clock=lambda: datetime(2026, 11, 11, 21, 30, tzinfo=MADRID),
                 check_config=lambda: settings.load(tmp_path) == saved)
    with run.lock():
        run.ask("r1", "observer", "primera")
        assert len(calls) == 1
        (tmp_path / "PAUSED").write_text("2026-11-29", encoding="utf-8")
        with pytest.raises(Stopped, match="paused"):
            run.ask("r1", "observer", "segunda")
        (tmp_path / "PAUSED").unlink()
        settings.save_overrides(tmp_path, {"live_authorized": False})
        with pytest.raises(Stopped, match="settings changed"):
            run.ask("r1", "observer", "tercera")
    assert len(calls) == 1 and not (tmp_path / "run.lock").exists()
    assert [e["reason"] for e in Diary(tmp_path).entries("run_stopped")] == ["paused", "settings changed"]
    assert check(Diary(tmp_path)) == []


def test_a_tick_stopped_mid_run_says_so_releases_the_lock_and_leaves_the_review_to_do(tmp_path):
    cfg = conf(live_authorized=True)
    settings.save_overrides(tmp_path, cfg)
    saved = settings.load(tmp_path)

    class Revoking(Fake):
        def complete(self, system, prompt, max_output):  # the person revokes while the first call is in flight
            settings.save_overrides(tmp_path, {"live_authorized": False})
            return super().complete(system, prompt, max_output)

    run = Engine(tmp_path, saved, FakeInfinito(), lambda role, chosen: Revoking(role), live=True,
                 clock=lambda: datetime(2026, 11, 11, 21, 30, tzinfo=MADRID),
                 check_config=lambda: settings.load(tmp_path) == saved)
    assert run.tick() == "stopped before a model call: settings changed"
    assert not (tmp_path / "run.lock").exists() and run.diary.last("review_end") is None
    assert len(list(run.diary.entries("call"))) == 1  # the call in flight finished; nothing after it


def test_runner_refreshes_ledger_after_lock(tmp_path):
    day = date(2026, 11, 29)
    cfg = conf()
    run = engine(tmp_path, config=cfg)
    Ledger(tmp_path, cfg).charge(day, 0.25)
    with run.lock():
        assert run.ledger.spent(day) == pytest.approx(0.25)
