"""A selected proposal has distinct proposer and human confirmer, on one record."""
import re

import pytest

pytest.importorskip("httpx2")

from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401
from tests.test_remote_teams_page_v3 import acme_with_alfa, on, send  # noqa: F401

PROPOSAL = "No, aplazamos la revisión de Alfa."


def form_on(page):
    match = re.search(r'name="action" value="confirm_proposal"[^<]*>.*?</form>', page.text)
    if not match:
        return None
    return dict(re.findall(r'name="([^"]+)" value="([^"]+)"', match.group()))


@pytest.mark.parametrize("confirm_as", ["owner", "manager"])
def test_selected_confirmation_preserves_one_text_and_both_actors(on, confirm_as):
    base, _, folder = on
    ceo, bea, org, alfa = acme_with_alfa(base, folder)
    space_url = f"/teams?org={org}&space={alfa}"
    try:
        assert send(ceo, action="add_member", org=org, space=alfa, target="bea", role=(
            "manager" if confirm_as == "manager" else "member"), write="1").status_code == 303
        _, _, writer = app_session(base, [("company_list_orgs", {})], name="bea")
        _, _, reader = app_session(base, [("company_list_orgs", {})], name="ceo")
        assert send(bea, action="app_level", org=org, client=writer.client.client_id, level="add").status_code == 303
        assert send(ceo, action="app_level", org=org, client=reader.client.client_id, level="read").status_code == 303
        write = ("company_remember", {"org_id": org, "space_id": alfa, "statement": PROPOSAL, "kind": "decision"})
        (original,), _, _ = app_session(base, [write], storage=writer, name="bea")
        memory_id = re.search(r"Remembered as ([0-9a-f-]{36})", original).group(1)
        signer = ceo if confirm_as == "owner" else bea
        account = "ceo" if confirm_as == "owner" else "bea"
        form = form_on(signer.get(space_url))
        assert form["memory"] == memory_id
        if confirm_as == "owner":
            assert form_on(bea.get(space_url)) is None
        # The app repeats the same assertion, affecting weight but not displayed revision.
        app_session(base, [write], storage=writer, name="bea")
        assert form_on(signer.get(space_url))["expected_version"] == form["expected_version"]
        assert send(signer, **form).status_code == 303
        assert send(signer, **form).status_code == 303
        page = signer.get(space_url).text
        assert page.count(PROPOSAL) == 1 and "Propuesta por: bea · Prueba" in page
        assert len(re.findall(r'name="action" value="confirm_proposal"', page)) == 0
        (answer,), _, _ = app_session(base, [("company_recall", {"org_id": org, "query": "revisión",
            "space_ids": [alfa], "limit": 2})], storage=reader, name="ceo")
        line = next(line for line in answer.splitlines() if PROPOSAL in line)
        assert answer.count(PROPOSAL) == 1 and f"[{memory_id}]" in line
        assert "decision" in line and f"by: {account}, confirmed:" in line and "proposed by: bea · Prueba" in line
        (after,), _, _ = app_session(base, [write], storage=writer, name="bea")
        assert "this app did not confirm it" in after
        # Normalized variants can still reinforce weight, but must not be presented
        # as another approval or as different wording that was confirmed.
        variant = "No aplazamos la revisión de Alfa."
        (nearby,), _, _ = app_session(base, [(write[0], {**write[1], "statement": variant})],
                                     storage=writer, name="bea")
        assert "An existing decision was kept unchanged" in nearby
        (replayed,), _, _ = app_session(base, [("company_recall", {"org_id": org, "query": "revisión",
            "space_ids": [alfa], "limit": 2})], storage=reader, name="ceo")
        assert replayed == answer
    finally:
        ceo.close()
        bea.close()


@pytest.mark.parametrize("change", ["different-revision", "removed", "demoted"])
def test_confirmation_revalidates_current_proposal_and_role(on, change):
    base, _, folder = on
    ceo, bea, org, alfa = acme_with_alfa(base, folder)
    space_url = f"/teams?org={org}&space={alfa}"
    try:
        assert send(ceo, action="add_member", org=org, space=alfa, target="bea", role="manager",
                    write="1").status_code == 303
        assert send(ceo, action="remember", org=org, space=alfa, kind="proposal",
                    statement=PROPOSAL).status_code == 303
        form = form_on(bea.get(space_url))
        record = form["memory"]
        if change == "different-revision":
            # The revision of other displayed wording cannot serve as this proposal's revision.
            from src.infinito3.remote_teams import _proposal_version
            from types import SimpleNamespace
            form["expected_version"] = _proposal_version(
                SimpleNamespace(id=record, content="No aplazamos la revisión de Alfa."))
        elif change == "removed":
            assert send(ceo, action="forget", org=org, space=alfa, memory=record).status_code == 303
        else:
            assert send(ceo, action="add_member", org=org, space=alfa, target="bea", role="member",
                        write="1").status_code == 303
            assert form_on(bea.get(space_url)) is None
        response = send(bea, **form)
        message = ("La propuesta cambió." if change == "different-revision" else "No existe, o no es tuyo.")
        assert response.status_code == 200 and message in response.text
        page = ceo.get(space_url)
        if change == "removed":
            assert PROPOSAL not in page.text and form_on(page) is None
        else:
            assert PROPOSAL in page.text and form_on(page)["memory"] == record
        assert "Propuesta por:" not in page.text
    finally:
        ceo.close()
        bea.close()


def test_org_admin_without_a_space_seat_has_no_confirmation_control(on):
    base, _, folder = on
    ceo, bea, org, alfa = acme_with_alfa(base, folder)
    try:
        assert send(ceo, action="set_role", org=org, target="bea", role="org_admin").status_code == 303
        assert send(ceo, action="remember", org=org, space=alfa, kind="proposal",
                    statement=PROPOSAL).status_code == 303
        space_url = f"/teams?org={org}&space={alfa}"
        assert form_on(ceo.get(space_url)) is not None
        page = bea.get(space_url)
        assert PROPOSAL not in page.text and form_on(page) is None
    finally:
        ceo.close()
        bea.close()


@pytest.mark.parametrize("fails", ["before-audit-save", "after-audit-save"])
def test_confirmation_audit_recovers_after_interrupted_submit(on, monkeypatch, fails):
    from src.infinito3.remote_accounts import Accounts
    from src.infinito3.remote_teams import Teams

    base, _, folder = on
    ceo, bea, org, alfa = acme_with_alfa(base, folder)
    space_url = f"/teams?org={org}&space={alfa}"
    try:
        assert send(ceo, action="add_member", org=org, space=alfa, target="bea", role="manager",
                    write="1").status_code == 303
        _, _, writer = app_session(base, [("company_list_orgs", {})], name="bea")
        assert send(bea, action="app_level", org=org, client=writer.client.client_id, level="add").status_code == 303
        app_session(base, [("company_remember", {"org_id": org, "space_id": alfa,
            "statement": PROPOSAL, "kind": "decision"})], storage=writer, name="bea")
        owner_form = form_on(ceo.get(space_url))
        manager_form = form_on(bea.get(space_url))
        assert owner_form["expected_version"] == manager_form["expected_version"]

        backend = Teams(Accounts(folder))
        original = Teams._save
        injected = []

        def confirmation_audit(policy):
            return [row for row in policy["audit"] if row["action"] == "confirm_proposal"]

        def flaky(self, policy):
            if policy["id"] == org and confirmation_audit(policy) and not injected:
                injected.append(True)
                if fails == "after-audit-save":
                    original(self, policy)
                raise OSError("fixture: confirmation audit write interrupted")
            original(self, policy)

        with monkeypatch.context() as patch:
            patch.setattr(Teams, "_save", flaky)
            assert send(ceo, **owner_form).status_code == 500
        assert injected == [True]
        (visible,), _, _ = app_session(base, [("company_recall", {"org_id": org,
            "query": "revisión", "space_ids": [alfa]})], storage=writer, name="bea")
        assert visible.count(PROPOSAL) == 1 and "by: ceo, confirmed:" in visible
        timestamp = re.search(r"by: ceo, confirmed: ([^,]+),", visible).group(1)
        assert len(confirmation_audit(backend._load(org))) == (fails == "after-audit-save")

        # A current manager can resubmit the same displayed revision. The sealed
        # receipt, not the current submitter, supplies the audit attribution.
        assert send(bea, **manager_form).status_code == 303
        assert send(ceo, **owner_form).status_code == 303
        [event] = confirmation_audit(backend._load(org))
        assert event["actor"] == "ceo" and event["at"] == timestamp and event["target"] == alfa
        assert PROPOSAL not in str(event)
        (after,), _, _ = app_session(base, [("company_recall", {"org_id": org,
            "query": "revisión", "space_ids": [alfa]})], storage=writer, name="bea")
        assert after == visible
    finally:
        ceo.close()
        bea.close()


def test_confirmation_replay_does_not_restore_entries_outside_audit_window(monkeypatch):
    from src.infinito3 import remote_teams

    monkeypatch.setattr(remote_teams, "MAX_AUDIT", 2)
    recent = {"at": "2026-12-05T19:00:00+00:00", "actor": "ceo", "action": "remember"}
    newest = {**recent, "at": "2026-12-05T19:00:10+00:00"}
    policy = {"audit": [recent, newest]}
    stale = {"at": "2026-12-05T18:59:00+00:00", "actor": "ceo", "audit_event": "stale"}
    assert not remote_teams.Teams._project_confirmation_audit(policy, "alfa", stale)
    assert policy["audit"] == [recent, newest]
    repair = {**stale, "at": "2026-12-05T19:00:05+00:00", "audit_event": "repair"}
    assert remote_teams.Teams._project_confirmation_audit(policy, "alfa", repair)
    assert [row["at"] for row in policy["audit"]] == [repair["at"], newest["at"]]
    assert not remote_teams.Teams._project_confirmation_audit(policy, "alfa", repair)
