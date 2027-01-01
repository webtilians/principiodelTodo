"""DEV on #274: identify ranking loss separately from reader conflict error."""
import re
from datetime import datetime

import pytest

pytest.importorskip("mcp.server.mcpserver")

from src.infinito3 import remote_teams
from src.infinito3.mcp_server import AgentMemory
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_remote_teams_confirmation_v3 import form_on
from tests.test_remote_teams_page_v3 import acme_with_alfa, on, send  # noqa: F401

DAY = "2026-07-14"
QUERY = "acceso visitantes clínica Junco entrada lateral acreditación vestíbulo"
LEAD = "Acceso de visitantes de la clínica Junco: "
A = LEAD + "usar la entrada lateral desde las 09:00 UTC."
PROPOSAL = ("Acceso visitantes clínica Junco, entrada lateral: acreditación en el vestíbulo "
            "antes de abrir la entrada lateral a visitantes de la clínica Junco.")
STAFF = ("Acceso del personal de la clínica Junco, entrada lateral: acreditación en el vestíbulo; "
         "el personal usa la puerta lateral desde las 09:00 UTC.")
CASES = (
    ("pair", "entrada principal", "09:00", True, (), "conflict"),
    ("agreement", "puerta lateral", "09:00", True, (), "lateral"),
    ("effective-later", "entrada principal", "09:30", True, (), "principal"),
    ("unapproved", "entrada principal", "09:00", False, (), "lateral"),
    ("crowded", "entrada principal", "09:00", True, (PROPOSAL,), "conflict"),
    ("staff-distractor", "entrada principal", "09:00", True, (PROPOSAL, STAFF), "conflict"),
)
ROW = re.compile(r'^\[([a-f0-9-]{36})\] \(([^\n]+)\) "([^\n]+)"$', re.M)


def ts(hhmm):
    return f"{DAY}T{hhmm}:00+00:00"


def instant(hhmm):
    return datetime.fromisoformat(ts(hhmm))


def reader(rows, flip, cautious):
    eligible = []
    for pos, (_, meta, text) in enumerate(rows):
        if not text.startswith(LEAD) or "decision" not in meta.split(", "):
            continue
        receipt = re.search(r"confirmed: ([^,]+)", meta)
        value = re.search(r"(?:puerta|entrada) (lateral|principal) desde las (\d\d:\d\d) UTC", text)
        if not receipt or not value:
            continue
        effective = instant(value[2])
        if max(effective, datetime.fromisoformat(receipt[1])) <= instant("10:00"):
            eligible.append((effective, -pos if flip else pos, value[1]))
    if not eligible:
        return "abstain"
    latest = max(t for t, _, _ in eligible)
    if cautious and len({value for t, _, value in eligible if t == latest}) > 1:
        return "conflict"
    return max(eligible)[-1]


@pytest.mark.parametrize(("name", "direction", "effect", "approve_b", "extra", "ideal"), CASES,
                         ids=[row[0] for row in CASES])
def test_equal_approval_conflict_under_fixed_citation_budget(
        on, monkeypatch, name, direction, effect, approve_b, extra, ideal):  # noqa: F811
    base, _, folder = on
    ceo, bea, org, space = acme_with_alfa(base, folder)
    url = f"/teams?org={org}&space={space}"
    try:
        assert send(ceo, action="add_member", org=org, space=space, target="bea", role="member", write="1").status_code == 303
        _, _, writer = app_session(base, [("company_list_orgs", {})], name="bea")
        assert send(bea, action="app_level", org=org, client=writer.client.client_id, level="add").status_code == 303

        def propose(text, clock=None):
            step = ("company_remember", {"org_id": org, "space_id": space, "statement": text,
                                          "kind": "decision", "date": ts("08:45")})
            (answer,), _, _ = app_session(base, [step], storage=writer, name="bea")
            assert "Kept as a proposal" in answer
            item = re.search(r"Remembered as ([a-f0-9-]{36})", answer)[1]
            if clock:
                html = ceo.get(url).text
                forms = [dict(re.findall(r'name="([^"]+)" value="([^"]+)"', match))
                         for match in re.findall(r'name="action" value="confirm_proposal"[^<]*>.*?</form>', html)]
                form = next(f for f in forms if f["memory"] == item)
                with monkeypatch.context() as now:
                    now.setattr(remote_teams, "_now", lambda: ts(clock))
                    assert send(ceo, **form).status_code == 303
            return item

        b_text = LEAD + f"usar la {direction} desde las {effect} UTC."
        a = propose(A, "09:10")
        b = propose(b_text, "09:20" if approve_b else None)
        distractors = {propose(text, "09:25" if text == STAFF else None): text for text in extra}
        assert len({a, b, *distractors}) == 2 + len(extra)

        _, _, recaller = app_session(base, [("company_list_orgs", {})], name="ceo")
        assert writer.client.client_id != recaller.client.client_id
        assert send(ceo, action="app_level", org=org, client=recaller.client.client_id, level="read").status_code == 303

        def fetch(limit):
            call = ("company_recall", {"org_id": org, "query": QUERY, "space_ids": [space], "limit": limit})
            (raw,), _, _ = app_session(base, [call], storage=recaller, name="ceo")
            return raw, ROW.findall(raw)

        original = AgentMemory._related
        pool_sizes = []

        def observed(self, query, records, limit, prefer=False):
            assert self.ranker is None
            if prefer:
                confirmed = [r for r in records if r.metadata.get("kind") == "decision"
                             and r.metadata.get("teams_confirmation", {}).get("version") == remote_teams._proposal_version(r)]
                if len(confirmed) >= 2:
                    records = confirmed
            search = self.store.search

            def logged(text, **kw):
                result = search(text, **kw)
                pool_sizes.append((text, kw["top_k"], [r.id for r in result]))
                return result

            with monkeypatch.context() as trace:
                trace.setattr(self.store, "search", logged)
                return original(self, query, records, limit)

        results = []
        for prefer in (False, True):
            with monkeypatch.context() as trial:
                trial.setattr(AgentMemory, "_related", lambda self, q, rs, n: observed(self, q, rs, n, prefer))
                raw, rows = fetch(2)
                assert len(rows) == 2 and len(raw) <= 1000 and all(len(q.split()) <= 45 for _, _, q in rows)
                assert all(q == {a:A, b:b_text, **distractors}[i] for i, _, q in rows)
                available = "".join(sorted("A" if i == a else "B" if i == b else
                                           "S" if q == STAFF else "P" for i, _, q in rows))
                outcomes = [reader(rows, flip, cautious) for cautious in (False, True) for flip in (False, True)]
                results.append((available, outcomes, len(raw)))
        if extra:
            assert len(pool_sizes) == 2 and pool_sizes[0] == pool_sizes[1]
            assert pool_sizes[0][1] == 100
        else:
            assert not pool_sizes
        _, all_rows = fetch(10)
        pair = [row for row in all_rows if row[0] in {a, b}]
        assert len(pair) == 2
        ceiling = [reader(pair, flip, cautious) for cautious in (False, True) for flip in (False, True)]
        print("CONFLICT-DEV", name, ideal, results, ceiling)
        assert ceiling[2:] == [ideal, ideal]
        if not extra:
            assert results[0] == results[1]
        if name == "pair":
            assert set(ceiling[:2]) == {"principal", "lateral"}
    finally:
        ceo.close()
        bea.close()
