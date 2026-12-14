"""DEV1b tests over frozen synthetic cases; not an LLM benchmark."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord, MemoryStatus
from observatory.mam_semantic_dev1b import (
    extract_combined, extract_natural, parse_explicit, verify,
)
from observatory.mam_sqlite_dev1 import Grant, extract, retrieve
from tests.mam_semantic_dev1b_fixture import CASES, DATE, OTHER, TARGET


SCOPE = ("account-a", "museum", "entrance")
TRUST = Grant(SCOPE, True, True)
CREATED = datetime(2026, 4, 2, 8)
END = datetime(2026, 4, 2, 18, tzinfo=timezone.utc)
REV_ID = "c1111111-2222-4333-8444-555555555555"


def record(text, key=TARGET, **meta):
    return MemoryRecord(content=text, id=key, kind=MemoryKind.EPISODIC,
                        importance=0.5, created_at=CREATED, metadata=meta)


def output(candidate):
    if candidate is None:
        return None
    c = candidate.claim
    return c.action, c.value, c.target, c.effective.isoformat()


@pytest.mark.parametrize("text,expected", CASES)
def test_frozen_explicit_cases(text, expected):
    original = record(text)
    candidate = extract_combined(original, TRUST, SCOPE)
    assert output(candidate) == expected
    if candidate:
        c = candidate.claim
        assert original.content[c.start:c.end] == c.excerpt == text
        assert c.received == CREATED.replace(tzinfo=timezone.utc)


def test_paired_extraction_counts():
    strict = [output(extract(record(text), TRUST, SCOPE)) for text, _ in CASES]
    combined = [output(extract_combined(record(text), TRUST, SCOPE)) for text, _ in CASES]
    assert sum(a == gold for a, (_, gold) in zip(strict, CASES)) == 14
    assert sum(a == gold for a, (_, gold) in zip(combined, CASES)) == 22
    assert sum(a is not None for a in strict) == 0
    assert sum(a is not None for a in combined) == 8


def test_exact_quote_does_not_verify_wrong_claim():
    text = CASES[2][0]
    original = record(text, REV_ID)
    proposal = parse_explicit(text)
    assert verify(original, TRUST, SCOPE, proposal) is not None
    for wrong in (
        replace(proposal, action="assert"),
        replace(proposal, target=OTHER),
        replace(proposal, value="sala azul"),
        replace(proposal, effective=proposal.effective + timedelta(hours=1)),
        replace(proposal, effective=proposal.effective.replace(tzinfo=None)),
        replace(proposal, start=1),
        replace(proposal, end=len(text)-1),
        replace(proposal, excerpt=text[:-1]),
    ):
        assert verify(original, TRUST, SCOPE, wrong) is None
        assert extract_natural(original, TRUST, SCOPE, proposer=lambda _: wrong) is None
    negative = record(CASES[8][0])
    false_quote = replace(proposal, start=0, end=len(negative.content),
                          excerpt=negative.content)
    assert verify(negative, TRUST, SCOPE, false_quote) is None


def test_filter_before_proposer_sees_source():
    original = record(CASES[0][0])

    def forbidden(_):
        pytest.fail("untrusted original exposed to proposer")

    for grant in (replace(TRUST, authorized=False), replace(TRUST, authority_verified=False),
                  replace(TRUST, proposal=True), replace(TRUST, scope=("other",))):
        assert extract_natural(original, grant, SCOPE, proposer=forbidden) is None
    assert extract_natural(replace(original, status=MemoryStatus.FORGOTTEN),
                           TRUST, SCOPE, proposer=forbidden) is None
    assert extract_natural(record(original.content, kind="proposal"),
                           TRUST, SCOPE, proposer=forbidden) is None


def test_strict_fallback_is_preserved():
    text = "Vigente desde 2026-04-02T10:00Z: norte"
    original = record(text)
    assert extract_combined(original, TRUST, SCOPE) == extract(original, TRUST, SCOPE)
    assert extract_combined(original, TRUST, SCOPE).claim.value == "norte"


def test_real_sqlite_natural_transition_and_purge():
    anchor = record(CASES[0][0])
    revision = record(f"Se reemplaza la decisión {TARGET} por «puerta sur» desde el "
                      "2 de abril de 2026 a las 12:00 UTC.", REV_ID)
    db = SQLiteCognitiveMemoryStore(":memory:")
    try:
        # Exact distractor outside scope occupies a top-two slot.
        db.add(revision, alone=True)
        db.add(record(revision.content, OTHER), alone=True)
        db.add(anchor, alone=True)
        grants = {TARGET: TRUST, REV_ID: TRUST, OTHER: Grant(("other",), True, True)}
        before = [(r.id, r.access_count, r.updated_at) for r in db.all()]
        opts = dict(as_of=END, known_at=END, directed=True)
        baseline = retrieve(db, revision.content, SCOPE, grants, **opts)
        assert baseline.resolution.status == "insufficient"
        combined = retrieve(db, revision.content, SCOPE, grants,
                            extractor=extract_combined, **opts)
        assert combined.selected_ids == (REV_ID, TARGET)
        assert combined.directed_calls == 1
        assert combined.resolution.value == "puerta sur"
        assert combined.resolution.status == "last_visible_unverified"
        assert [(r.id, r.access_count, r.updated_at) for r in db.all()] == before
        assert db.purge([TARGET]) == 1
        after = retrieve(db, revision.content, SCOPE, grants,
                         extractor=extract_combined, **opts)
        assert TARGET not in after.selected_ids
        assert TARGET not in after.resolution.evidence_ids
        assert after.resolution.status == "insufficient"
    finally:
        db.close()
