"""E12-B TEST-only contracts, not DEV or CONFIRM scientific evidence."""
from dataclasses import replace
from datetime import date

import pytest

from observatory.e12b_query_evidence import (
    Assessment, EvidenceSpan, Inventory, Reference, Source, assess_evidence, plan_query,
)


DAY = date(2026, 12, 2)
UUID = "551bc0ff-1564-4af3-8699-5ff270f0e1c9"


def source(key="one", text="PR #238 was merged and tests passed.", kind="fact", **changes):
    return replace(Source(key, text, DAY, kind, True, True, True, True), **changes)


def evidence(record, facet="detail", **changes):
    return replace(EvidenceSpan(record.id, 0, len(record.text), record.text, facet), **changes)


@pytest.mark.parametrize("query,route,facet", [
    ("¿En qué estado está IAM?", "semantic", "state"),
    ("What results did we get?", "semantic", "outcome"),
    ("Recupera el dossier MAM-v1 completo", "document", "document"),
    ("¿Qué relación hay entre IAM y MAM?", "association", "relation"),
    ("Find the link between Alpha and Beta", "association", "relation"),
    ("¿Cuántos recuerdos tengo?", "inventory", "count"),
    ("¿Qué acordamos?", "semantic", "decision"),
    ("Which proposals are pending?", "semantic", "proposal"),
    ("¿Qué significa esta frase?", "semantic", "detail"),
])
def test_query_hints_are_multilabel_and_keep_semantic_fallback(query, route, facet):
    plan = plan_query(query)
    assert route in plan.routes and "semantic" in plan.routes
    assert facet in plan.facets
    if route == "association":
        assert not plan.temporal_unresolved and "temporal" not in plan.routes


def test_exact_references_and_temporal_constraints_are_not_discarded():
    plan = plan_query("Estado y resultados del PR #238 y ticket ABC-123 a fecha de 2026-12-02")
    assert set(plan.facets) == {"state", "outcome"}
    assert {"literal", "temporal", "semantic"} <= set(plan.routes)
    assert Reference("pr", "238") in plan.references
    assert Reference("ticket_key", "ABC-123") in plan.references
    assert plan.start is None and plan.end == DAY
    assert not plan.needs_current and not plan.temporal_unresolved
    assert plan_query("Busca " + UUID.upper()).references == (Reference("uuid", UUID),)
    assert "exact_id" in plan_query(UUID).routes
    assert not plan_query("He leído 238 recuerdos").references
    assert not plan_query("Compare 2026-12-02 and 2026-12-01").references
    assert plan_query("Estado del PR #238").needs_current


@pytest.mark.parametrize("query", [
    "¿Qué pasó ayer?", "Desde el lunes", "Estado a fecha de 2026-02-30",
    "Entre 2026-12-02 y 2026-11-01", "Entre 2026-12-02 y otro día",
    "After 2026-12-02", "Compare 2026-10-01, 2026-11-01, 2026-12-01",
])
def test_unresolved_temporal_questions_are_not_silently_normalized(query):
    plan = plan_query(query)
    assert plan.temporal_unresolved
    assert assess_evidence(plan, [], []).verdict == "clarify_temporal"


def test_explicit_interval_and_exhaustive_intent():
    plan = plan_query("Cronología completa entre 2026-11-01 y 2026-12-02")
    assert (plan.start, plan.end) == (date(2026, 11, 1), DAY)
    assert plan.needs_inventory and not plan.temporal_unresolved
    assert plan_query("Todos los pendientes").needs_inventory


@pytest.mark.parametrize("query", ["", "  "])
def test_empty_query_is_refused(query):
    with pytest.raises(ValueError):
        plan_query(query)


def test_all_facets_and_exact_reference_needed_and_review_is_not_truth():
    plan = plan_query("Estado y resultados de PR #238")
    record = source()
    partial = assess_evidence(plan, [record], [evidence(record, "state")])
    assert partial.verdict == "expand" and partial.missing_facets == ("outcome",)
    result = assess_evidence(plan, [record],
                             [evidence(record, "state"), evidence(record, "outcome")])
    assert result.verdict == "ready_for_review"
    assert result.semantic_review_required
    assert not result.missing_facets and not result.missing_references
    assert result.valid_spans == 2


def test_reference_must_match_exactly_and_each_requested_reference_is_checked():
    plan = plan_query("PR #238 y PR #239")
    near = source(text="PR #2380 and PR #239 were reviewed.")
    result = assess_evidence(plan, [near], [evidence(near)])
    assert result.missing_references == (Reference("pr", "238"),)
    assert result.verdict == "expand"
    exact = source(text="PR #238 and PR #239 were reviewed.")
    assert assess_evidence(plan, [exact], [evidence(exact)]).verdict == "ready_for_review"


def test_uuid_is_covered_only_by_the_original_not_a_mention():
    plan = plan_query("Busca " + UUID)
    mention = source(text="See " + UUID)
    assert assess_evidence(plan, [mention], [evidence(mention)]).missing_references == (
        Reference("uuid", UUID),)
    original = source(key=UUID, text="Original words without its own identifier.")
    assert assess_evidence(plan, [original], [evidence(original)]).verdict == "ready_for_review"


@pytest.mark.parametrize("change", [{"active": False}, {"complete": False}])
def test_inactive_or_truncated_sources_cannot_cover_facets(change):
    original = source(**change)
    result = assess_evidence(plan_query("PR #238"), [original], [evidence(original)])
    assert result.verdict == "expand" and result.valid_spans == 0


@pytest.mark.parametrize("change", [
    {"start": -1}, {"end": 9999}, {"start": True}, {"quote": "Invented"},
    {"quote": ""}, {"end": 0}, {"facet": "unknown"}, {"source_id": "foreign"},
])
def test_unavailable_or_fabricated_fragments_are_rejected_without_echoing_ids(change):
    original = source()
    result = assess_evidence(plan_query("PR #238"), [original], [evidence(original, **change)],
                             can_expand=False)
    assert result.verdict == "abstain" and result.valid_spans == 0
    assert result.rejected_spans == 1
    assert "foreign" not in repr(result)


def test_duplicate_source_ids_fail_closed_and_duplicate_spans_do_not_inflate():
    original = source()
    plan = plan_query("PR #238")
    with pytest.raises(ValueError):
        assess_evidence(plan, [original, original], [])
    span = evidence(original)
    result = assess_evidence(plan, [original], [span, span])
    assert result.valid_spans == 1 and result.rejected_spans == 1


@pytest.mark.parametrize("kind", ["proposal", "assumption", "to_verify", "pending", ""])
def test_unconfirmed_categories_cannot_certify_current_state(kind):
    original = source(kind=kind)
    result = assess_evidence(plan_query("Estado de PR #238"), [original],
                             [evidence(original, "state")])
    assert result.verdict == "expand" and result.missing_facets == ("state",)


def test_current_verification_is_required_not_just_a_recent_timestamp():
    original = source(current_verified=False)
    plan = plan_query("Estado de PR #238")
    assert assess_evidence(plan, [original], [evidence(original, "state")]).verdict == "expand"
    verified = replace(original, current_verified=True)
    assert assess_evidence(plan, [verified], [evidence(verified, "state")]).verdict == "ready_for_review"


def test_historical_dates_do_not_admit_future_or_unverified_validity():
    plan = plan_query("Estado de PR #238 a fecha de 2026-12-02")
    for record in (source(day=date(2026, 12, 3)), source(temporal_verified=False)):
        result = assess_evidence(plan, [record], [evidence(record, "state")])
        assert result.verdict == "expand"
    record = source(day=date(2026, 12, 1), current_verified=False)
    assert assess_evidence(plan, [record], [evidence(record, "state")]).verdict == "ready_for_review"


def test_document_requires_independent_manifest_and_each_part():
    plan = plan_query("Dossier MAM-v1 completo")
    a = source("a", "MAM-v1 part 1", "proposal")
    b = source("b", "MAM-v1 part 2", "proposal")
    manifest = Inventory(("a", "b"), ("a", "b"), True)
    only_a = [evidence(a, "document")]
    assert assess_evidence(plan, [a, b], only_a).inventory_complete is False
    result = assess_evidence(plan, [a, b], only_a, inventory=manifest)
    assert result.verdict == "expand" and result.inventory_complete is False
    both = only_a + [evidence(b, "document")]
    result = assess_evidence(plan, [a, b], both, inventory=manifest)
    assert result.inventory_complete and result.verdict == "ready_for_review"


@pytest.mark.parametrize("manifest", [
    Inventory(("a", "a"), ("a",), True),
    Inventory(("a",), ("a", "a"), True),
    Inventory(("a", "missing"), ("a", "missing"), True),
    Inventory(("a",), (), True),
    Inventory(("a",), ("a",), False),
    Inventory((), (), True),
])
def test_document_cannot_close_from_duplicate_missing_or_unverified_inventory(manifest):
    plan = plan_query("Dossier completo")
    a = source("a", "Part 1", "proposal")
    result = assess_evidence(plan, [a], [evidence(a, "document")], inventory=manifest)
    assert result.inventory_complete is False and result.verdict == "expand"


def test_count_needs_inventory_and_deterministic_aggregation_not_a_quote():
    plan = plan_query("¿Cuántos recuerdos hay?")
    a = source("a", "There are 999 memories.")
    span = evidence(a, "count")
    assert assess_evidence(plan, [a], [span]).verdict == "expand"
    result = assess_evidence(plan, [a], [span], inventory=Inventory(("a",), ("a",), True))
    assert result.verdict == "review_aggregate"
    assert result.inventory_complete and result.missing_facets == ("count",)
    assert result.semantic_review_required


def test_conflicting_annotation_blocks_review_even_if_duplicate():
    plan = plan_query("PR #238")
    record = source()
    span = evidence(record)
    result = assess_evidence(plan, [record], [span, replace(span, conflict=True)],
                             can_expand=False)
    assert result.conflict and result.verdict == "abstain"


def test_empty_evidence_is_not_a_proof_of_absence():
    plan = plan_query("¿Qué sabemos sobre un tema desconocido?")
    assert assess_evidence(plan, [], []).verdict == "expand"
    result = assess_evidence(plan, [], [], can_expand=False)
    assert result.verdict == "abstain" and result.semantic_review_required
