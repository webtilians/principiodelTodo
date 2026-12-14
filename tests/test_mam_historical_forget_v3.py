"""DEV only: retain replaced evidence, never resurrect deleted active evidence."""
import json
import re
from datetime import datetime, timezone

import pytest

pytest.importorskip("mcp.server.mcpserver")

from src.infinito3 import mcp_server
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter, link_in

PROJECT = "Olivo"
A = "Acceso viajeros recepción Olivo: usar entrada lateral."
B = "Acceso viajeros recepción Olivo: usar entrada principal."
W = "Acceso viajeros recepción Olivo: queda retirada la instrucción de usar entrada lateral."
QUOTES = {A: "A", B: "B", W: "withdrawn"}
EXTRA = ["Olivo: hay macetas en el jardín.", "Olivo: el material de oficina tiene coste mensual."]
ROW = re.compile(r'^\[([a-f0-9-]{36})\] \(([^\n]+)\) "([^\n]+)"$', re.M)
DAY = "2026-07-14"
CASES = (
    ("late", "09:00", "13:15", "decision", B, ("B", "A")),
    ("future", "14:00", "09:00", "decision", B, ("A", "A")),
    ("proposed", "09:00", "09:00", "proposal", B, ("A", "A")),
    ("withdrawal", "09:00", "09:00", "decision", W, ("withdrawn", "withdrawn")),
    ("forget", "14:00", "09:00", "decision", B, ("A", "A")),
)
RECALL = ("recall", {"query": "acceso viajeros recepción Olivo", "project": PROJECT, "limit": 2})


def stamp(hhmm):
    return datetime.fromisoformat(f"{DAY}T{hhmm}:00+00:00")


def exact(memory_id):
    return "get_memory", {"memory_id": memory_id}


def page(memory_id):
    return "memory_page", {"memory_ids": [memory_id]}


def read(raw, arm, known=False):
    candidates = []
    for _, about, quote in ROW.findall(raw):
        if quote not in QUOTES:
            continue
        if arm == "stock":
            candidates.append((len(candidates), QUOTES[quote]))
            continue
        if "decision" not in about.split(", "):
            continue
        fields = dict(re.findall(r"(effective|observed)=([^,]+)", about))
        effective = datetime.fromisoformat(fields["effective"])
        observed = datetime.fromisoformat(fields["observed"])
        claim_time = observed if arm == "observed" else effective
        if claim_time <= stamp("10:00") and not (
            arm == "dual" and known and observed > stamp("10:00")
        ):
            candidates.append((claim_time, QUOTES[quote]))
    return max(candidates)[1] if candidates else "abstain"


@pytest.mark.parametrize(("case", "effective", "receipt", "kind", "second", "gold"), CASES,
                         ids=[row[0] for row in CASES])
def test_historical_read_uses_current_active_evidence(
        server, monkeypatch, case, effective, receipt, kind, second, gold):  # noqa: F811
    base, _, _ = server
    name = "demoolivo"
    projected = False
    original_line = mcp_server._line
    original_record = mcp_server.MemoryRecord
    clock = iter(map(stamp, ("07:30", receipt, "13:20", "13:21")))
    stored_clock = {}
    search_calls = []
    original_related = mcp_server.AgentMemory._related

    def record(*args, **kwargs):
        now = next(clock).replace(tzinfo=None)
        return original_record(*args, created_at=now, updated_at=now, **kwargs)

    def related(self, query, memories, count):
        assert self.ranker is None
        original_search = self.store.search

        def search(query, **options):
            hits = original_search(query, **options)
            search_calls.append((len(memories), count, options["top_k"], len(hits)))
            assert options["record_access"] is False
            return hits

        with monkeypatch.context() as trace:
            trace.setattr(self.store, "search", search)
            return original_related(self, query, memories, count)

    def render(record, cut=None):
        line = original_line(record, cut)
        if projected and record.content in QUOTES:
            instant = record.created_at
            assert instant.utcoffset() is None  # SQLite stores a UTC-naive server timestamp here
            observed = instant.replace(tzinfo=timezone.utc)
            recorded_date = datetime.fromisoformat(record.metadata["said_at"])
            stored_clock[record.content] = (recorded_date, observed)
            line = line.replace(") \"", f", effective={recorded_date.isoformat()}, "
                                f"observed={observed.isoformat()}) \"", 1)
        return line

    monkeypatch.setattr(mcp_server, "MemoryRecord", record)
    monkeypatch.setattr(mcp_server, "_line", render)
    monkeypatch.setattr(mcp_server.AgentMemory, "_related", related)

    def remember(text, effective, kind):
        return "remember", {"statement": text, "project": PROJECT,
                            "date": stamp(effective).isoformat(), "kind": kind}

    writes = [remember(A, "08:00", "decision"), remember(second, effective, kind)]
    writes += [remember(text, "08:00", "fact") for text in EXTRA]
    answers, _, storage = app_session(base, writes, mode="signup", name=name)
    assert not any(result.is_error for result in storage.results)
    assert all(answer.startswith("Remembered as ") for answer in answers), answers
    ids = [re.match(r"Remembered as ([a-f0-9-]{36})", answer)[1] for answer in answers]
    assert len(set(ids)) == 4
    a, b = ids[:2]

    def session(*steps):
        answers, _, storage = app_session(base, list(steps), name=name)
        assert not any(result.is_error for result in storage.results)
        return answers

    def measure(expected, label, retained):
        nonlocal projected
        projected = False
        stock, first, second_exact = session(RECALL, exact(a), exact(b))
        projected = True
        (candidate,) = session(RECALL)
        baseline_rows, candidate_rows = ROW.findall(stock), ROW.findall(candidate)
        assert [(i, quote) for i, _, quote in baseline_rows] == [
            (i, quote) for i, _, quote in candidate_rows
        ]
        wanted = {a, b} if retained else {b}
        assert {i for i, _, q in candidate_rows if q in QUOTES} == wanted
        assert len(candidate_rows) <= 2 and max(len(stock), len(candidate)) <= 1000
        assert all(len(q.split()) <= 45 for _, _, q in candidate_rows)
        assert search_calls[-2:] == [(4 if retained else 3, 2, 100, 4 if retained else 3)] * 2
        first, second_exact = json.loads(first), json.loads(second_exact)
        assert first["found"] == retained
        if retained:
            assert first["memory"]["content"] == A
            assert stored_clock[A] == (stamp("08:00"), stamp("07:30"))
        else:
            assert A not in stock + candidate and a not in stock + candidate
            assert first["memory"] is None
        assert second_exact["memory"]["content"] == second
        assert stored_clock[second] == (stamp(effective), stamp(receipt))
        for mode, known, ideal in zip(("applied", "known"), (False, True), expected):
            results = (read(stock, "stock"), read(candidate, "effective"),
                       read(candidate, "observed"), read(candidate, "dual", known))
            print("HISTORY", label, mode, ideal, *results, len(stock), len(candidate), search_calls[-2:])
            assert results[-1] == ideal
        return candidate

    before = measure(gold, case, True)
    if case == "late":
        (cross,), _, _ = app_session(base, [exact(a)], mode="signup", name="demoolivoother")
        assert not json.loads(cross)["found"] and A not in cross
    if case != "forget":
        return
    (asked,) = session(page(a))
    token = link_in(asked).group(1)
    with browser() as client:
        confirm = enter(client, base, name, link=token)
        assert confirm.status_code == 200 and A in confirm.text
        done = client.post(base + "/memory", data={"action": "delete", "csrf": csrf_of(confirm),
                                                 "r": token, "id": [a]})
        assert done.status_code == 200 and "Se ha borrado 1 recuerdo." in done.text
        assert "caducado" in client.get(base + "/memory", params={"r": token}).text
    measure(("abstain", "abstain"), "after-forget", False)
    (reopen,) = session(page(a))
    assert "unknown ids" in reopen and "/memory" not in reopen and A not in reopen
    assert [read(before, "dual", known) for known in (False, True)] == ["A", "A"]
    print("HISTORY stale-projection counterfactual A A")
