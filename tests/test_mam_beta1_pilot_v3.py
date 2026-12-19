"""MAM-BETA-1 local pilot (observatory/mam_beta1_pilot.py): the authorized local provider, the daily cap over
sessions, what is saved on the PC and how forgetting reaches it. Synthetic data written for these tests only."""
import io
import json
from pathlib import Path

import pytest

from observatory import mam_beta1_pilot as pilot
from src.infinito3 import mam_beta1, mam_beta1_reader as reader
from src.infinito3.mcp_server import AgentMemory

INTRO = ("I booked Elm Hall on Friday at 15:40 and Pine Room on Monday at 10:40. "
         "One shoot covers travel. I collect stamps.")
EXTRACTION = dict(text=json.dumps(dict(events=[dict(venue="Elm Hall", day="Friday", time="15:40"),
                                               dict(venue="Pine Room", day="Monday", time="10:40")],
                                       detail="One shoot covers travel", preference="I collect stamps")),
                  finish="stop", tokens=3)


class FakeOllama:
    """urlopen for tests: /api/tags and /api/chat, recording every request."""

    def __init__(self, digest=pilot.DIGEST, content='{"signal":"unclear"}', done="stop", prompt=10, output=5):
        self.digest, self.content, self.done, self.prompt, self.output = digest, content, done, prompt, output
        self.requests = []

    def __call__(self, request, timeout=None):
        body = json.loads(request.data) if request.data else None
        self.requests.append((request.full_url, body))
        if request.full_url.endswith("/api/tags"):
            out = dict(models=[dict(name=pilot.MODEL, digest=self.digest)])
        else:
            out = dict(message=dict(content=self.content), done_reason=self.done,
                       prompt_eval_count=self.prompt, eval_count=self.output)
        return io.BytesIO(json.dumps(out).encode())


def test_the_provider_is_loopback_only(tmp_path):
    with pytest.raises(ValueError):
        pilot.OllamaProvider(pilot.Ledger(tmp_path), url="http://example.com:11434")


def test_the_provider_asks_the_authorized_model_and_logs_tokens_only(tmp_path):
    fake = FakeOllama()
    provider = pilot.OllamaProvider(pilot.Ledger(tmp_path / "ledger"), opener=fake)
    answer = provider("PRIVATE WORDS", reader.DECISION_CAP, 2.0)
    assert answer == dict(text='{"signal":"unclear"}', finish="stop", tokens=15)
    url, body = fake.requests[-1]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["model"] == "llama3.1:8b" and body["format"] == "json" and body["stream"] is False
    assert body["options"]["temperature"] == 0 and body["options"]["num_predict"] == reader.DECISION_CAP
    assert body["messages"] == [dict(role="user", content="PRIVATE WORDS")]
    ledger = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "ledger").glob("*.jsonl"))
    assert json.loads(ledger)["tokens"] == 15 and "PRIVATE" not in ledger


def test_a_cut_answer_is_marked_and_d_rejects_it(tmp_path):
    for fake in (FakeOllama(done="length"), FakeOllama(prompt=pilot.OPTIONS["num_ctx"])):
        answer = pilot.OllamaProvider(pilot.Ledger(tmp_path), opener=fake)("x", 256, 2.0)
        assert answer["finish"] == "length"
        with pytest.raises(ValueError):
            reader.strict(answer)


def test_another_model_under_the_same_name_is_refused(tmp_path):
    fake = FakeOllama(digest="0" * 64)
    with pytest.raises(RuntimeError):
        pilot.OllamaProvider(pilot.Ledger(tmp_path), opener=fake)("x", 256, 2.0)
    assert all(not url.endswith("/api/chat") for url, _ in fake.requests)


def test_the_daily_cap_holds_over_sessions(tmp_path):
    first = pilot.Ledger(tmp_path, calls=2, tokens=1000)
    first.record(10)
    first.record(10)
    fake = FakeOllama()
    later_session = pilot.OllamaProvider(pilot.Ledger(tmp_path, calls=2, tokens=1000), opener=fake)
    with pytest.raises(RuntimeError):
        later_session("x", 256, 2.0)
    assert fake.requests == []
    by_tokens = pilot.Ledger(tmp_path / "t", calls=200, tokens=100)
    by_tokens.record(100)
    assert not by_tokens.room()


class Replay:
    def __call__(self, prompt, cap, timeout):
        if cap == reader.EXTRACT_CAP:
            return EXTRACTION if prompt == reader.EXTRACT + INTRO else dict(text="not json", finish="stop", tokens=1)
        return dict(text=json.dumps(dict(signal="unclear")), finish="stop", tokens=1)


@pytest.fixture
def shadow(monkeypatch):
    monkeypatch.setenv(mam_beta1.FLAG, "shadow")
    fresh = mam_beta1.Shadow(provider=Replay())
    monkeypatch.setattr(mam_beta1, "_SHADOW", fresh)
    yield fresh
    fresh.stop()


def saved(folder: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in folder.glob("*.json")) if folder.exists() else ""


def test_saves_counts_apart_from_cases_and_forgetting_reaches_the_disk(shadow, tmp_path):
    memory = AgentMemory(str(tmp_path / "memory.db"))
    mam_beta1.attach(memory, mam_beta1.LOCAL)
    data = tmp_path / "pilot"
    saver = pilot.Saver(data, shadow, memory.store, "run2", dict(run="run2"))
    saver.watch(memory)
    first = memory.remember(INTRO).split()[2].rstrip(".")
    memory.remember("Friday for styling, 10:40 for travel.")
    assert shadow.drain()
    assert saver.save()
    assert not saver.save()  # nothing changed: nothing rewritten
    report = json.loads((data / "aggregates" / "run2.json").read_text(encoding="utf-8"))
    assert report["aggregate"]["states"] == 1
    assert "Elm Hall" not in saved(data / "aggregates") and first not in saved(data / "aggregates")
    assert "Elm Hall" in saved(data / "cases")
    # an earlier session saved a case from the same memory
    pilot._write(data / "cases" / "run1.json", json.loads((data / "cases" / "run2.json").read_text(encoding="utf-8")))
    memory.forget([first])
    assert "Elm Hall" not in saved(data / "cases") and first not in saved(data / "cases")
    saver.save(force=True)
    assert "Elm Hall" not in saved(data / "cases")
    memory.close()


def test_saved_cases_of_memories_already_gone_are_dropped(shadow, tmp_path):
    memory = AgentMemory(str(tmp_path / "memory.db"))
    kept = memory.remember("Pine Room stays booked.").split()[2].rstrip(".")
    data = tmp_path / "pilot"
    pilot._write(data / "cases" / "old.json", [dict(messages=["gone words"], sources=["no-such-id"], state={}),
                                               dict(messages=["kept words"], sources=[kept], state={})])
    pilot.Saver(data, shadow, memory.store, "run", {}).prune()
    assert "gone words" not in saved(data / "cases") and "kept words" in saved(data / "cases")
    memory.close()


def test_prepare_uses_this_checkout_a_test_memory_and_no_vault(tmp_path):
    environ = dict(INFINITO_OPENCLAW="on", INFINITO_MAM_BETA1_ACCOUNTS="someone", INFINITO_LOCAL_MEMORY="off")
    modules, path = {}, []
    src = pilot.prepare(tmp_path / "data", environ, modules, path)
    assert path[0] == str(src) and src == pilot.ROOT / "src"
    assert modules["pykeepass"] is None
    assert environ == dict(INFINITO_LOCAL_MEMORY="on", INFINITO_MEMORY_DB=str(tmp_path / "data" / "memory.db"),
                           INFINITO_MAM_BETA1="shadow")


def test_status_sums_counts_and_applies_the_protocol_rules(tmp_path):
    for run, valid in (("a", 0), ("b", 1)):
        pilot._write(tmp_path / "aggregates" / f"{run}.json", dict(aggregate=dict(
            counts=dict(extraction_attempts=2, extraction_valid=valid, states_opened=valid), routes={"pre": 1},
            provenance={"ok": valid}, tap_ms=dict(p50=0.01, p95=0.02 + valid, n=2))))
    pilot.Ledger(tmp_path / "ledger").record(40)
    report = pilot.status(tmp_path)
    assert report["runs"] == 2 and report["runs_with_valid_extraction"] == 1 and report["states_opened"] == 1
    assert report["insufficient_evidence"] and not report["stop_rule_extraction_under_5pct"]
    assert report["tap_p95_ms_max"] == 1.02 and list(report["model_calls"].values()) == [dict(calls=1, tokens=40)]


def test_the_pilot_shadow_keeps_the_protocol_budgets_but_30_s_per_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(mam_beta1, "_SHADOW", None)
    ledger = pilot.Ledger(tmp_path)
    ledger.record(40)
    provider = Replay()
    shadow = pilot.install_shadow(mam_beta1, provider, ledger)
    try:
        assert mam_beta1.shadow() is shadow and shadow.provider is provider
        assert shadow.budgets.seconds_per_decision == pilot.SECONDS_PER_DECISION == 30.0
        assert shadow.budgets == mam_beta1.Budgets(seconds_per_decision=30.0)
        assert shadow._day[1:] == (1, 40)
        with pytest.raises(RuntimeError):
            pilot.install_shadow(mam_beta1, provider, ledger)
    finally:
        shadow.stop()


def test_a_decision_under_30_s_is_kept_and_a_slower_one_is_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv(mam_beta1.FLAG, "shadow")
    monkeypatch.setattr(mam_beta1, "_SHADOW", None)
    ticks, real = [0.0, 12.0, 100.0, 131.0], mam_beta1.time.monotonic
    monkeypatch.setattr(mam_beta1.time, "monotonic", lambda: ticks.pop(0) if ticks else real())
    shadow = pilot.install_shadow(mam_beta1, Replay(), pilot.Ledger(tmp_path))
    try:
        assert shadow._ask("x", reader.DECISION_CAP)["finish"] == "stop"  # 12 s: kept
        with pytest.raises(mam_beta1.Abstain) as why:
            shadow._ask("x", reader.DECISION_CAP)  # 31 s: abstains
        assert why.value.reason == "timeout"
    finally:
        monkeypatch.undo()
        shadow.stop()
