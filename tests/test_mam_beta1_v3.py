"""MAM-BETA-1 (docs/MAM_BETA1_PROTOCOL_2026-12-19.md): the isolated S1.16-D reader and its shadow beside the memory.

Synthetic data written for these tests only; nothing from the #388 case banks. The parity with #388 itself is
observatory/mam_beta1_parity.py (test_parity_with_388 runs its quick form when the git objects are available).
"""
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.infinito3 import mam_beta1, mam_beta1_reader as reader
from src.infinito3.mcp_server import AgentMemory

ROOT = Path(__file__).resolve().parents[1]
INTRO = ("I booked Elm Hall on Friday at 15:40 and Pine Room on Monday at 10:40. "
         "One shoot covers travel. I collect stamps.")


def answer(obj=None, finish="stop", tokens=3, raw=None):
    return dict(text=raw if raw is not None else json.dumps(obj), finish=finish, tokens=tokens)


EXTRACTION = answer(dict(events=[dict(venue="Elm Hall", day="Friday", time="15:40"),
                                 dict(venue="Pine Room", day="Monday", time="10:40")],
                         detail="One shoot covers travel", preference="I collect stamps"))


def tracked(*messages):
    state = reader.extract(INTRO, EXTRACTION)
    state["history"] = [INTRO, *messages]
    return state


def ids(state):
    return {e["venue"]: e["id"] for e in state["events"]}


# --- the isolated reader ------------------------------------------------------------------------------------------

def test_prompts_are_the_frozen_ones():
    # SHA-256 of the #388 prompts (observatory/mam_beta1_parity.py p1 checks they are equal to #388's).
    assert hashlib.sha256(reader.RULE.encode()).hexdigest() == \
        "f78ad36a24e5024c66867f523f65417efea7e1a8f7929992fb6b739ecbd639c6"
    assert hashlib.sha256(reader.EXTRACT.encode()).hexdigest() == \
        "7e0660f6d58a0e2f45dbd6f2ec70273f55289bc61755cfbe2feed7b75fb80793"


def test_extraction_is_source_bound():
    state = reader.extract(INTRO, EXTRACTION)
    a, b = state["offsets"]["detail"]
    assert INTRO[a:b] == "One shoot covers travel"
    invented = answer(dict(events=[dict(venue="Oak Yard", day="Friday", time="15:40")],
                           detail="One shoot covers travel", preference="I collect stamps"))
    with pytest.raises(ValueError):
        reader.extract(INTRO, invented)
    with pytest.raises(ValueError):
        reader.extract(INTRO, answer(raw='{"events": []}'))
    with pytest.raises(ValueError):
        reader.extract(INTRO, dict(EXTRACTION, finish="length"))


def test_direct_binding_needs_one_explicit_positive_relation():
    state = tracked("Friday for styling, 10:40 for travel.")
    router = reader.Router()
    plan = router.plan(state)
    assert plan[0] == "direct" and plan[1] is None
    proof = router.decide(state, plan, None)
    assert proof["event"] == ids(state)["Pine Room"] and proof["quote"] == "10:40"
    assert state["history"][-1][proof["start"]:proof["end"]] == proof["quote"] and proof["turn"] == 1
    assert state["journal"][-1] == dict(action="accept", candidates=[], active=proof, route="direct")
    for message in ("Maybe travel at Pine Room.", "No travel at Pine Room.", "Travel at Pine Room?",
                    "Travel at Pine Room or Elm Hall.", "Travel at Pine Room. Travel at Elm Hall.",
                    "If travel at Pine Room.", "Travel at Pine Room and Elm Hall."):
        assert reader.Router().plan(tracked(message))[0] != "direct", message


def test_a_topic_switch_is_held_and_keeps_the_proof():
    state = tracked("Friday for styling, 10:40 for travel.")
    router = reader.Router()
    proof = router.decide(state, router.plan(state), None)
    state["proof"], state["current"] = proof, proof["event"]
    state["history"].append("The styling is at Elm Hall.")
    plan = router.plan(state)
    assert plan[0] == "hold"
    assert router.decide(state, plan, None) == proof
    assert state["journal"][-1]["action"] == "foreign"


def test_a_conflict_keeps_both_alternatives_with_their_origin():
    state = tracked("Friday for styling, 10:40 for travel.")
    router = reader.Router()
    proof = router.decide(state, router.plan(state), None)
    state["proof"], state["current"] = proof, proof["event"]
    state["history"].append("The agency says travel is at Elm Hall instead; the records disagree.")
    plan = router.plan(state)
    assert plan[1] is not None and plan[1].startswith(reader.RULE)
    result = router.decide(state, plan, answer(dict(signal="conflict")))
    assert result is None
    pending = state["journal"][-1]["candidates"]
    assert state["journal"][-1]["action"] == "suspend"
    assert proof in pending
    assert any(p["turn"] == 2 and p["event"] == ids(state)["Elm Hall"] for p in pending)
    for p in pending:
        assert reader.anchored(state["history"], p)


def test_an_invalid_answer_stays_invalid():
    state = tracked("Pine Room is nearby.")
    router = reader.Router()
    plan = router.plan(state)
    with pytest.raises(ValueError):
        router.decide(state, plan, answer(dict(signal="target:9")))
    with pytest.raises(ValueError):
        router.decide(tracked("Pine Room is nearby."), plan, answer(raw='{"signal": 3}'))


def test_step_reports_invalid_and_returns_a_json_copy():
    state = reader.extract(INTRO, EXTRACTION)
    router = reader.Router()
    state, proof, invalid = reader.step(router, state, INTRO, lambda prompt: answer(dict(signal="unclear")))
    assert invalid is None and state["history"] == [INTRO]
    state, proof, invalid = reader.step(router, state, "Pine Room is nearby.",
                                        lambda prompt: answer(dict(signal="target:7")))
    assert proof is None and invalid == "unavailable signal"
    assert json.loads(json.dumps(state)) == state


# --- the shadow ---------------------------------------------------------------------------------------------------

class Replay:
    """A provider for tests: the extraction for INTRO, 'unclear' for every decision, and nothing else."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, cap, timeout):
        self.prompts.append((cap, prompt))
        if cap == reader.EXTRACT_CAP:
            if prompt == reader.EXTRACT + INTRO:
                return EXTRACTION
            return answer(raw="not json")
        return answer(dict(signal="unclear"))


@pytest.fixture
def shadow(monkeypatch):
    monkeypatch.setenv(mam_beta1.FLAG, "shadow")
    monkeypatch.setenv(mam_beta1.ACCOUNTS, "")
    fresh = mam_beta1.Shadow()
    monkeypatch.setattr(mam_beta1, "_SHADOW", fresh)
    yield fresh
    fresh.stop()


def memory_with_shadow(tmp_path, name="memory.db", scope=mam_beta1.LOCAL):
    memory = AgentMemory(str(tmp_path / name))
    tap = mam_beta1.attach(memory, scope)
    return memory, tap


def test_flag_off_attaches_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(mam_beta1.FLAG, raising=False)
    memory = AgentMemory(str(tmp_path / "m.db"))
    assert mam_beta1.attach(memory, mam_beta1.LOCAL) is None
    assert memory.shadow is None and memory.store.on_purge is None
    memory.close()


def test_flag_off_server_and_local_never_load_the_module(tmp_path):
    code = ("import sys, threading; sys.path.insert(0, 'src'); "
            "from infinito3.mcp_server import AgentMemory; "
            f"m = AgentMemory({str(tmp_path / 'm.db')!r}); m.remember('I like green tea.'); "
            "m.forget([r.id for r in m.store.all()]); "
            "print('infinito3.mam_beta1' in sys.modules, "
            "any(t.name == 'infinito-mam-beta1' for t in threading.enumerate()))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("INFINITO_MAM_BETA1")}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False"]


def test_only_opted_in_accounts(shadow, tmp_path, monkeypatch):
    memory = AgentMemory(str(tmp_path / "a.db"))
    assert mam_beta1.attach(memory, "ana@example.org") is None
    monkeypatch.setenv(mam_beta1.ACCOUNTS, "Enrique@example.org")
    assert mam_beta1.attach(memory, "enrique@example.org") is not None
    other = AgentMemory(str(tmp_path / "b.db"))
    assert mam_beta1.attach(other, "ana@example.org") is None
    memory.close()
    other.close()


SCRIPT = [
    ("remember", (INTRO,), {}),
    ("remember", ("Friday for styling, 10:40 for travel.",), {}),
    ("remember", ("The deadline for Acme is Friday.",), dict(kind="decision", project="Acme", source="email")),
    ("remember", ("My password is hunter2-Secret!",), {}),
    ("remember", ("Where is Pine Room?",), {}),
    ("remember", (INTRO,), {}),
    ("remember_many", ([dict(statement="Elm Hall has parking."), dict(statement="I collect stamps.")],),
     dict(project="Trip")),
    ("recall", ("travel",), {}),
    ("recall", ("parking",), dict(project="Trip")),
    ("list_memories", (), {}),
    ("overview", (), {}),
]


def run_script(memory):
    outputs = []
    for name, args, kwargs in SCRIPT:
        outputs.append(getattr(memory, name)(*args, **kwargs))
    first = memory.store.all()[0].id
    outputs.append(memory.forget([first], keep=["I still collect stamps."]))
    outputs.append(memory.recall("stamps"))
    rows = [(r.content, r.kind.value, r.status.value, {k: v for k, v in r.metadata.items() if k != "said_at"},
             r.supersedes_id is not None) for r in memory.store.all(include_inactive=True)]
    return outputs, rows


def normalize(outputs, rows):
    text = json.dumps([outputs, rows], sort_keys=True, default=str)
    seen = {}
    text = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                  lambda m: seen.setdefault(m.group(), f"id{len(seen)}"), text)
    return text


def test_flag_on_changes_no_answer_and_no_stored_row(shadow, tmp_path, monkeypatch):
    replay = Replay()
    shadow.provider = replay
    on, tap = memory_with_shadow(tmp_path, "on.db")
    assert tap is not None
    with_shadow = run_script(on)
    assert shadow.drain()
    monkeypatch.delenv(mam_beta1.FLAG)
    off = AgentMemory(str(tmp_path / "off.db"))
    without = run_script(off)
    assert normalize(*with_shadow) == normalize(*without)
    stats = shadow.aggregate()["counts"]
    assert stats["observed"] >= 5 and stats["extraction_valid"] == 1 and stats["excluded_reinforced"] == 1
    assert replay.prompts and all(p.startswith((reader.EXTRACT, reader.RULE)) for _, p in replay.prompts)
    on.close()
    off.close()


def test_without_a_provider_every_model_step_is_an_abstention(shadow, tmp_path):
    memory, _ = memory_with_shadow(tmp_path)
    memory.remember(INTRO)
    memory.remember("Friday for styling, 10:40 for travel.")
    assert shadow.drain()
    report = shadow.aggregate()
    assert report["counts"]["extraction_abstain_no_provider"] == 2
    assert report["states"] == 0 and report["counts"].get("calls", 0) == 0
    memory.close()


def test_network_failures_and_timeouts_are_abstentions(shadow, tmp_path):
    def broken(prompt, cap, timeout):
        raise OSError("network down")

    shadow.provider = broken
    memory, _ = memory_with_shadow(tmp_path)
    assert memory.remember(INTRO).startswith("Remembered as ")
    assert shadow.drain()
    assert shadow.aggregate()["counts"]["extraction_abstain_provider_error"] == 1

    def slow(prompt, cap, timeout):
        time.sleep(0.05)
        return EXTRACTION

    shadow.provider = slow
    shadow.budgets = mam_beta1.Budgets(seconds_per_decision=0.01)
    memory.remember("I booked Oak Yard on Sunday at 09:00. One shoot covers travel. I bake bread.")
    assert shadow.drain()
    assert shadow.aggregate()["counts"]["extraction_abstain_timeout"] == 1
    memory.close()


def test_budgets_cap_calls(shadow, tmp_path):
    shadow.budgets = mam_beta1.Budgets(calls_per_day=1)
    shadow.provider = Replay()
    memory, _ = memory_with_shadow(tmp_path)
    memory.remember(INTRO)
    memory.remember("I booked Oak Yard on Sunday at 09:00. One shoot covers travel. I bake bread.")
    assert shadow.drain()
    counts = shadow.aggregate()["counts"]
    assert counts["calls"] == 1 and counts["extraction_abstain_budget_calls"] >= 1
    memory.close()


def test_a_full_queue_never_blocks_a_write(shadow, tmp_path):
    release = threading.Event()

    def stuck(prompt, cap, timeout):
        release.wait(5)
        return answer(raw="{}")

    shadow.provider = stuck
    shadow._queue = __import__("queue").Queue(maxsize=2)
    memory, _ = memory_with_shadow(tmp_path)
    spent = []
    for n in range(12):
        begin = time.perf_counter()
        assert memory.remember(f"Fact number {n} about the garden.").startswith("Remembered as ")
        spent.append(time.perf_counter() - begin)
    release.set()
    assert shadow.drain()
    assert shadow.aggregate()["counts"]["dropped_queue_full"] >= 1
    assert max(spent) < 2.0
    memory.close()


def test_sessions_people_and_projects_never_share_a_state(shadow, tmp_path, monkeypatch):
    shadow.provider = Replay()
    now = [1000.0]
    shadow.clock = lambda: now[0]
    mine, _ = memory_with_shadow(tmp_path, "mine.db")
    monkeypatch.setenv(mam_beta1.ACCOUNTS, "ana@example.org")
    hers = AgentMemory(str(tmp_path / "hers.db"))
    mam_beta1.attach(hers, "ana@example.org")
    mine.remember(INTRO)
    hers.remember("Friday for styling, 10:40 for travel.")
    mine.remember("Friday for styling, 10:40 for travel.", project="Trip")
    assert shadow.drain()
    local = shadow.cases(mam_beta1.LOCAL)
    assert len(local) == 1 and local[0]["state"]["history"] == [INTRO]
    assert shadow.cases("ana@example.org") == []
    mine.remember("Friday for styling, 10:40 for travel.")
    assert shadow.drain()
    assert len(shadow.cases(mam_beta1.LOCAL)[0]["state"]["history"]) == 2
    now[0] += 31 * 60
    mine.remember("10:40 for travel, Friday for styling.")
    assert shadow.drain()
    assert len(shadow.cases(mam_beta1.LOCAL)[0]["state"]["history"]) == 2
    assert shadow.aggregate()["counts"]["sessions_opened"] == 4
    mine.close()
    hers.close()


def test_forgetting_drops_derived_state_before_the_delete_returns(shadow, tmp_path):
    shadow.provider = Replay()
    memory, _ = memory_with_shadow(tmp_path)
    first = memory.remember(INTRO).split()[2].rstrip(".")
    memory.remember("Friday for styling, 10:40 for travel.")
    assert shadow.drain()
    assert len(shadow.cases(mam_beta1.LOCAL)) == 1
    memory.forget([first])
    assert shadow.cases(mam_beta1.LOCAL) == []
    assert all(INTRO not in str(case) for case in shadow.cases(mam_beta1.LOCAL))
    assert shadow.aggregate()["counts"]["states_forgotten"] == 1
    memory.close()


def test_excluded_writes_never_reach_the_shadow(shadow, tmp_path):
    memory, _ = memory_with_shadow(tmp_path)
    memory.remember("A photo of the beach.", photo="p1")
    memory.remember("Arrived at the office.", origin="observed", event="e1")
    memory.remember("I like green tea.")
    memory.remember("I like green tea.")
    assert shadow.drain()
    counts = shadow.aggregate()["counts"]
    assert counts["excluded_photo"] == 1 and counts["excluded_origin"] == 1
    assert counts["excluded_reinforced"] == 1 and counts["observed"] == 1
    memory.close()


def test_expiry_flag_off_and_account_removal_empty_the_shadow(shadow, tmp_path, monkeypatch):
    shadow.provider = Replay()
    now = [0.0]
    shadow.clock = lambda: now[0]
    memory, tap = memory_with_shadow(tmp_path)
    memory.remember(INTRO)
    assert shadow.drain() and shadow.cases(mam_beta1.LOCAL)
    now[0] += 24 * 3600 + 1
    shadow._expire()
    assert shadow.cases(mam_beta1.LOCAL) == []
    memory.remember("I booked Oak Yard on Sunday at 09:00. One shoot covers travel. I bake bread.")
    assert shadow.drain()
    monkeypatch.setenv(mam_beta1.FLAG, "off")
    tap.observe([], datetime.utcnow())
    assert shadow.aggregate()["sessions"] == 0
    shadow._scopes["ana@example.org"] = mam_beta1._Scope()
    mam_beta1.purge_scope("ana@example.org")
    assert "ana@example.org" not in shadow._scopes
    memory.close()


def test_account_removal_purges_its_scope(shadow, tmp_path):
    pytest.importorskip("cryptography")
    from src.infinito3.remote_accounts import Accounts

    accounts = Accounts(tmp_path)
    accounts.create("ana@example.org", "a long enough password 123")
    shadow._scopes["ana@example.org"] = mam_beta1._Scope()
    assert accounts.remove("ana@example.org")
    assert "ana@example.org" not in shadow._scopes


def test_nothing_leaks_to_logs_the_aggregate_or_disk(shadow, tmp_path, caplog):
    shadow.provider = Replay()
    before = set(tmp_path.rglob("*"))
    caplog.set_level(logging.DEBUG)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        memory, _ = memory_with_shadow(tmp_path)
        memory.remember(INTRO)
        memory.remember("Friday for styling, 10:40 for travel.")
        assert shadow.drain()
        report = json.dumps(shadow.aggregate())
    finally:
        logging.getLogger().removeHandler(handler)
    logged = caplog.text + stream.getvalue()
    for word in ("Elm", "Pine", "travel", "stamps", "styling", "10:40"):
        assert word not in report and word not in logged
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}", report)
    created = {p.name for p in set(tmp_path.rglob("*")) - before}
    assert created <= {"memory.db", "memory.db-wal", "memory.db-shm"}
    memory.close()


def test_provenance_of_every_kept_state(shadow, tmp_path):
    shadow.provider = Replay()
    memory, _ = memory_with_shadow(tmp_path)
    memory.remember(INTRO)
    memory.remember("Friday for styling, 10:40 for travel.")
    assert shadow.drain()
    report = shadow.aggregate()
    assert report["provenance"] == {"ok": 1} and report["counts"].get("route_direct") == 1
    case = shadow.cases(mam_beta1.LOCAL)[0]
    proof = case["state"]["proof"]
    assert case["messages"][proof["turn"]][proof["start"]:proof["end"]] == proof["quote"] == "10:40"
    memory.close()


def test_the_tap_is_cheap(shadow, tmp_path):
    memory, _ = memory_with_shadow(tmp_path)
    for n in range(300):
        memory.remember(f"Fact number {n} about the garden and the {n % 7} roses.")
    assert shadow.drain()
    tap = shadow.aggregate()["tap_ms"]
    assert tap["n"] == 300 and tap["p95"] < 20  # G4's 2 ms is measured on Enrique's PC, not on CI runners
    memory.close()


def test_teams_and_private_addresses_never_get_a_shadow(shadow, monkeypatch):
    pytest.importorskip("cryptography")
    from src.infinito3.remote import SealedMemories

    class Owners:
        def __init__(self, root):
            self.root = root

        def memory_folder(self, name):
            return self.root / name

    import tempfile
    monkeypatch.setenv(mam_beta1.ACCOUNTS, "ana@example.org")
    with tempfile.TemporaryDirectory() as root:
        key = os.urandom(32)
        seen = {}
        for kind, sealed in (("teams", SealedMemories(Owners(Path(root)))),
                             ("account", SealedMemories(Owners(Path(root)), shadow=True))):
            sealed.use("ana@example.org", key, lambda m, kind=kind: seen.setdefault(kind, m.shadow) and "", writes=False)
        assert seen["teams"] is None and seen["account"] is not None


def test_parity_with_388():
    """The quick form of P1 against #388's own code, when this clone has its git objects (not on shallow CI)."""
    commit = json.loads((ROOT / "docs" / "MAM_BETA1_MANIFEST_2026-12-19.json").read_text())["reference"]["commit"]
    found = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if found.returncode:
        pytest.skip("the #388 commit is not in this clone")
    done = subprocess.run([sys.executable, "-I", str(ROOT / "observatory" / "mam_beta1_parity.py"), "p1", "--quick"],
                          capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert json.loads(done.stdout)["identical"] is True
