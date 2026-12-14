"""DEV0 unit contracts: no product, model, retrieval or CONFIRM results."""
from dataclasses import replace
from datetime import datetime

import pytest

from observatory.mam_unified_contract import Claim, Original, resolve


SCOPE = ("tenant-a", "museum", "opening")
OTHER = ("tenant-a", "museum", "staff")


def t(clock):
    return datetime.fromisoformat("2026-04-02T" + clock.replace("Z", "+00:00"))


def claim(key, value, *, action="assert", target=None, received="08:00Z",
          effective="08:00Z", scope=SCOPE, **extra):
    excerpt = f"{key}: {action} {value} {target}"
    return Claim(key, scope, action, value, target, t(received), t(effective),
                 0, len(excerpt), excerpt, True, True, **extra)


def originals(rows):
    return {c.key: Original(c.key, c.scope, c.excerpt, True, True) for c in rows}


def read(rows, *, snapshot=None, at="18:00Z", known="18:00Z", complete=True, limit=2):
    return resolve(rows, originals(rows) if snapshot is None else snapshot, SCOPE,
                   as_of=t(at), known_at=t(known),
                   coverage_certified=complete, evidence_limit=limit)


def test_replacement_and_withdrawal_never_resurrect_predecessor():
    a = claim("a", "north")
    b = claim("b", "south", action="replace", target="a", effective="10:00Z")
    c = claim("c", None, action="revoke", target="b", effective="12:00Z")
    assert read([a, b]).status == "active"
    assert read([a, b]).value == "south"
    assert read([a, b, c], at="11:00Z").value == "south"
    # Full chain needs three distinct originals, exceeding the fixed budget.
    answer = read([a, b, c])
    assert answer.status == "insufficient" and answer.value is None
    assert read([b, c]).status == "insufficient"
    direct = claim("d", None, action="revoke", target="a", effective="12:00Z")
    assert read([a, direct]).status == "revoked"


def test_competing_equal_time_values_are_order_independent():
    a, b = claim("a", "north"), claim("b", "south")
    assert read([a, b]) == read([b, a])
    assert read([a, b]).status == "conflict"
    assert read([a, b], complete=False).status == "visible_conflict"
    assert read([a, b], limit=1).status == "insufficient"


def test_effective_received_and_approval_cutoffs_are_distinct():
    a = claim("a", "north")
    b = claim("b", "south", action="replace", target="a",
              received="11:00Z", effective="10:00Z", requires_approval=True,
              approved_at=t("14:00Z"))
    assert read([a, b], known="10:30Z").value == "north"
    assert read([a, b], known="12:00Z").value == "north"
    assert read([a, b], at="09:30Z").value == "north"
    assert read([a, b]).value == "south"
    assert read([a, replace(b, approved_at=None)]).value == "north"


def test_provenance_scope_and_forgotten_sources():
    a = claim("a", "north")
    b = claim("b", "south", action="replace", target="a", effective="10:00Z")
    rows = [a, b]
    snap = originals(rows)
    for invalid in (
        replace(snap["b"], active=False),
        replace(snap["b"], authorized=False),
        replace(snap["b"], text="changed original"),
        replace(snap["b"], scope=OTHER),
        replace(snap["b"], key="wrong"),
    ):
        result = read(rows, snapshot={**snap, "b": invalid})
        assert result.status == "last_visible_unverified"
        assert result.evidence_ids == ("a",)
    result = read(rows, snapshot={"a": snap["a"]})
    assert result.evidence_ids == ("a",)
    assert result.status != "active"
    forgotten = read(rows, snapshot={"b": snap["b"]}, at="09:00Z")
    assert forgotten.status == "insufficient" and "a" not in forgotten.evidence_ids
    for invalid_claim in (replace(b, semantic_verified=False),
                          replace(b, authority_verified=False),
                          replace(b, start=-1)):
        assert read([a, invalid_claim], snapshot=snap).status == "last_visible_unverified"
    unrelated = claim("c", None, action="revoke", target="a", scope=OTHER)
    assert read([a, unrelated]).value == "north"


def test_missing_coverage_is_not_currentness():
    a = claim("a", "north")
    b = claim("b", None, action="revoke", target="a")
    assert read([a], complete=False).status == "last_visible_unverified"
    assert read([a, b], complete=False).status == "insufficient"
    assert read([b]).status == "insufficient"


def test_aware_instants_and_bad_clock():
    a = claim("a", "north", effective="09:00Z")
    b = claim("b", "south", effective="11:00+02:00")
    assert read([a, b], at="09:00Z").status == "conflict"
    with pytest.raises(ValueError):
        read([a], at="18:00")
    assert read([replace(a, effective=t("09:00"))]).status == "insufficient"


def test_cycle_and_bad_transition_are_not_certified():
    a = claim("a", "north", action="replace", target="b")
    b = claim("b", "south", action="replace", target="a")
    assert read([a, b]).status == "insufficient"
    c = claim("c", "north", effective="12:00Z")
    d = claim("d", "south", action="replace", target="c", effective="10:00Z")
    assert read([c, d]).status == "insufficient"
    assert read([c, replace(c, value="other")]).status == "insufficient"
