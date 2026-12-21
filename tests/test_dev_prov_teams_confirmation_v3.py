"""DEV-PROV-11: actual human/app write order in local Teams."""
import re

import pytest

pytest.importorskip("httpx2")

from src.infinito3.remote_accounts import Accounts
from src.infinito3.remote_teams import Teams
from tests.test_remote_accounts_v3 import PASSWORD, app_session, server  # noqa: F401
from tests.test_remote_teams_page_v3 import acme_with_alfa, on, send  # noqa: F401

SAME = "En Alfa confirmamos la fecha de la revisión: el 18 de marzo."
DIFFERENT = "En Alfa confirmamos la fecha de la revisión: el 25 de marzo."


@pytest.mark.parametrize(("order", "decision", "proposal", "expected"), [
    ("app-only", None, SAME, (("proposal", "bea · Prueba", SAME),)),
    ("person-only", SAME, None, (("decision", "ceo", SAME),)),
    ("app-first", SAME, SAME, (("proposal", "bea · Prueba", SAME),)),
    ("person-first", SAME, SAME, (("decision", "ceo", SAME),)),
    ("different", DIFFERENT, SAME, (("decision", "ceo", DIFFERENT), ("proposal", "bea · Prueba", SAME))),
])
def test_teams_confirmation_and_exact_duplicate_order(on, order, decision, proposal, expected):
    base, _, folder = on
    ceo, bea, org, alfa = acme_with_alfa(base, folder)
    try:
        assert send(ceo, action="add_member", org=org, space=alfa, target="bea", role="member",
                    write="1").status_code == 303
        _, _, writer = app_session(base, [("company_list_orgs", {})], name="bea")
        _, _, reader = app_session(base, [("company_list_orgs", {})], name="ceo")
        assert writer.client.client_id != reader.client.client_id
        for client, app, level in ((bea, writer, "add"), (ceo, reader, "read")):
            assert send(client, action="app_level", org=org, client=app.client.client_id,
                        level=level).status_code == 303
        read = {"org_id": org, "query": "fecha revisión Alfa", "space_ids": [alfa], "limit": 2}

        accounts = Accounts(folder)
        teams = Teams(accounts)
        key = accounts.open("ceo", PASSWORD)

        def rows():
            return teams.memories(org, alfa, "ceo", key)

        def put_human():
            assert send(ceo, action="remember", org=org, space=alfa, statement=decision,
                        kind="decision").status_code == 303

        def put_app():
            (answer,), _, _ = app_session(base, [("company_remember", {"org_id": org, "space_id": alfa,
                "statement": proposal, "kind": "decision", "source": "Borrador de agenda"})],
                storage=writer, name="bea")
            assert "Kept as a proposal" in answer
            return re.search(r"Remembered as ([0-9a-f-]{36})", answer).group(1)

        if proposal and order != "person-first":
            app_id = put_app()
            [first] = rows()
            assert first["id"] == app_id and first["kind"] == "proposal"
        if decision:
            put_human()
        if order == "person-first":
            [first] = rows()
            assert first["kind"] == "decision" and first["id"] == put_app()

        saved = rows()
        assert tuple(sorted((r["kind"], r["by"], r["text"]) for r in saved)) == expected
        if proposal and order != "person-first":
            assert next(r["id"] for r in saved if r["text"] == proposal) == app_id
        (full,), _, _ = app_session(base, [("company_recall", read)], storage=reader, name="ceo")
        # The MCP tool exposes all kinds together; only the backend accepts a kind filter.
        decisions = teams.recall(org, "ceo", key, read["query"], [alfa], 2, kind="decision")[0]["memories"]
        for kind, by, text in expected:
            assert full.count(text) == 1
            line = next(line for line in full.splitlines() if text in line)
            assert f", {kind}," in line and f"by: {by})" in line
            assert (text in {r["text"] for r in decisions}) == (kind == "decision")
    finally:
        ceo.close()
        bea.close()
