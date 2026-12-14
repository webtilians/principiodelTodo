"""DEV on the pinned #274 draft: proposal time, effective time and approval time."""
import re
from datetime import datetime

import pytest

pytest.importorskip("mcp.server.mcpserver")

from src.infinito3 import remote_teams
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_remote_teams_confirmation_v3 import form_on
from tests.test_remote_teams_page_v3 import acme_with_alfa, on, send  # noqa: F401

DAY = "2026-07-14"
CASES = (
    ("late", "08:30", "09:00", "13:15", ("B", "A")),
    ("future", "08:30", "14:00", "09:15", ("A", "A")),
    ("unapproved", "08:30", "09:00", None, ("A", "A")),
    ("early", "08:30", "09:00", "09:15", ("B", "B")),
    ("backdated", "07:01", "09:00", "13:15", ("B", "A")),
)


def ts(hhmm):
    return f"{DAY}T{hhmm}:00+00:00"


def instant(hhmm):
    return datetime.fromisoformat(ts(hhmm))


def quote(entrance, hhmm):
    return f"Acceso de viajeros en recepción: usar la entrada {entrance} desde las {hhmm} UTC."


def interpret(rows, policy, known):
    eligible = []
    for pos, (label, line, text) in enumerate(rows):
        if ", decision," not in line or "by: ceo, confirmed:" not in line:
            continue
        if policy == "positional":
            eligible.append((pos, label))
            continue
        effective = instant(re.search(r"desde las (\d\d:\d\d) UTC", text)[1])
        approval = datetime.fromisoformat(re.search(r"confirmed: ([^,]+)", line)[1])
        t = approval if policy == "confirmation-only" else effective
        if t <= instant("10:00") and not (policy == "dual" and known and approval > instant("10:00")):
            eligible.append((t, label))
    return max(eligible)[1] if eligible else "abstain"


@pytest.mark.parametrize(("name", "supplied", "effect", "confirmation", "expected"), CASES,
                         ids=[row[0] for row in CASES])
def test_teams_late_confirmation_uses_revision_and_server_actor(
        on, monkeypatch, name, supplied, effect, confirmation, expected):  # noqa: F811
    base, _, folder = on
    ceo, bea, org, space = acme_with_alfa(base, folder)
    url = f"/teams?org={org}&space={space}"
    try:
        assert send(ceo, action="add_member", org=org, space=space, target="bea", role="member", write="1").status_code == 303
        _, _, writer = app_session(base, [("company_list_orgs", {})], name="bea")
        assert send(bea, action="app_level", org=org, client=writer.client.client_id, level="add").status_code == 303
        a, b = quote("lateral", "08:00"), quote("principal", effect)

        def propose(text, date):
            write = ("company_remember", {"org_id": org, "space_id": space, "statement": text,
                       "kind": "decision", "date": ts(date)})
            (answer,), _, _ = app_session(base, [write], storage=writer, name="bea")
            assert "Kept as a proposal" in answer
            return re.search(r"Remembered as ([a-f0-9-]{36})", answer)[1], write

        def approve(item, at):
            form = form_on(ceo.get(url))
            assert form is not None and form["memory"] == item
            with monkeypatch.context() as clock:
                clock.setattr(remote_teams, "_now", lambda: ts(at))
                assert send(ceo, **form).status_code == 303

        a_id, _ = propose(a, "07:05")
        approve(a_id, "07:30")
        b_id, replay = propose(b, supplied)
        assert not form_on(bea.get(url))
        if confirmation:
            approve(b_id, confirmation)
            if name == "late":
                (answer,), _, _ = app_session(base, [replay], storage=writer, name="bea")
                assert f"Remembered as {b_id}" in answer and "this app did not confirm it" in answer

        _, _, reader = app_session(base, [("company_list_orgs", {})], name="ceo")
        assert reader.client.client_id != writer.client.client_id
        assert send(ceo, action="app_level", org=org, client=reader.client.client_id, level="read").status_code == 303
        recall = ("company_recall", {"org_id": org, "query": "acceso viajeros recepción",
                                     "space_ids": [space], "limit": 2})
        (payload,), _, _ = app_session(base, [recall], storage=reader, name="ceo")
        rows = []
        for line in payload.splitlines():
            for label, item, text in (("A", a_id, a), ("B", b_id, b)):
                if f"[{item}]" in line:
                    assert line.endswith(f'"{text}"')
                    rows.append((label, line, text))
        assert {label for label, _, _ in rows} == {"A", "B"} and len(rows) == 2
        assert len(payload) <= 1000 and all(len(text.split()) <= 45 for _, _, text in rows)
        lines = {label: row for label, row, _ in rows}
        assert f"by: ceo, confirmed: {ts('07:30')}, proposed by: bea · Prueba" in lines["A"]
        if confirmation:
            assert f"by: ceo, confirmed: {ts(confirmation)}, proposed by: bea · Prueba" in lines["B"]
        else:
            assert ", proposal, by: bea · Prueba" in lines["B"] and "confirmed:" not in lines["B"]
        assert ts(supplied) not in lines["B"]
        for known, gold in zip((False, True), expected):
            answers = [interpret(rows, rule, known) for rule in
                       ("positional", "effective-only", "confirmation-only", "dual")]
            print("TEAMS-DEV", name, "known" if known else "applied", gold, *answers, len(payload))
            assert answers[-1] == gold
    finally:
        ceo.close()
        bea.close()
