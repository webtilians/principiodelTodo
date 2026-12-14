"""Offline DEV1d contracts. Mock review is not proof of semantic accuracy."""
from copy import deepcopy
import json

import pytest

from observatory.mam_dev1d import (
    EXTRACT_PROMPT, OPTIONS, PROPOSAL_SCHEMA, REVIEW_PROMPT, REVIEW_SCHEMA,
    article_match, evaluate, parse_hypothesis, parse_review, run_local, summary,
)
from observatory.mam_free_text_dev1c import Reply
from tests.mam_dev1d_regression_fixture import (
    APPROVE, CLAIM, CLOCK, FIELDS, RULE_FIELDS, RULE_TEXT, TARGET, TEXT,
)


def raw(claim=CLAIM):
    return json.dumps({"claim": claim}, ensure_ascii=False)


def reply(packet):
    return Reply(packet, 1, 10, 5)


def test_field_evidence_is_bound_and_exact():
    hypothesis, bad = parse_hypothesis(raw(), TEXT)
    assert not bad
    assert hypothesis.fields() == FIELDS
    for span in hypothesis.evidence.values():
        assert TEXT[span.start:span.end] == span.quote


@pytest.mark.parametrize("key,value", [
    ("value", "null"), ("value", "NULL"), ("value", None), ("value", "carga inventada"),
    ("value", "puerta de carg"), ("action", "revoke"), ("target", "anterior"),
    ("target", "00000000-0000-0000-0000-000000000000"),
    ("effective", "2026-09-18T10:00"), ("effective", "2026-09-31T10:00Z"),
    ("effective", "2026-09-18T10:00+01:99"), ("extra", True),
])
def test_bad_proposals_fail_closed(key, value):
    claim = deepcopy(CLAIM)
    claim[key] = value
    assert parse_hypothesis(raw(claim), TEXT) == (None, True)


@pytest.mark.parametrize("key,value", [
    ("intent", "invented"), ("action", None), ("target", "Acta definitiva"),
    ("value", "Acta definitiva"), ("time", "null"), ("extra", "Acta definitiva"),
])
def test_bad_evidence_fails_closed(key, value):
    claim = deepcopy(CLAIM)
    claim["evidence"][key] = value
    assert parse_hypothesis(raw(claim), TEXT) == (None, True)


def test_missing_duplicate_and_ambiguous_evidence():
    claim = deepcopy(CLAIM)
    del claim["evidence"]["time"]
    assert parse_hypothesis(raw(claim), TEXT) == (None, True)
    assert parse_hypothesis(raw(), TEXT + " Acta definitiva") == (None, True)
    assert parse_hypothesis('{"claim":null,"claim":null}', TEXT) == (None, True)
    assert parse_hypothesis('{"claim":null}', TEXT) == (None, False)


def test_null_fields_are_action_specific():
    claim = deepcopy(CLAIM)
    claim.update(action="revoke", value=None)
    claim["evidence"]["value"] = None
    h, bad = parse_hypothesis(raw(claim), TEXT)
    # This is deliberately wrong semantics for this text but valid structure.
    assert h.action == "revoke" and not bad
    claim["evidence"]["value"] = "puerta de carga"
    assert parse_hypothesis(raw(claim), TEXT) == (None, True)


def test_rules_first_never_calls_model_or_loses_rule():
    def forbidden(*args):
        pytest.fail("rule case called model")
    row, = evaluate((("rule", RULE_TEXT, RULE_FIELDS),), forbidden, forbidden)
    assert row["R"] == row["H"] == row["J"] == RULE_FIELDS
    assert row["status"] == "rule"
    assert summary([row])["stages"]["proposal"]["calls"] == 0


def test_reviewer_sees_full_original_and_can_reject():
    calls = []
    original = "Borrador no aprobado. " + TEXT
    def ask(text):
        assert text == original
        return reply(raw())
    def review(text, h):
        calls.append(text)
        assert h.fields() == FIELDS
        assert text.startswith("Borrador no aprobado")
        return reply(json.dumps({**APPROVE, "intent": "contradicted"}))
    row, = evaluate((("negative", original, None),), ask, review)
    assert calls == [original]
    assert row["H"] == FIELDS and row["J"] is None
    assert row["status"] == "review_rejected"


@pytest.mark.parametrize("verdict,status", [
    ({**APPROVE, "time": "uncertain"}, "review_rejected"),
    ({**APPROVE, "action": "contradicted"}, "review_rejected"),
    ({**APPROVE, "value": True}, "malformed_review"),
    ({**APPROVE, "confidence": 1}, "malformed_review"),
    ({"intent": "supported"}, "malformed_review"),
])
def test_reviewer_uncertain_or_invalid_never_promotes(verdict, status):
    row, = evaluate((("p", TEXT, FIELDS),), lambda _: reply(raw()),
                    lambda *_: reply(json.dumps(verdict)))
    assert row["H"] == FIELDS and row["J"] is None
    assert row["status"] == status


def test_duplicate_review_key_rejected():
    assert parse_review('{"intent":"supported","intent":"supported"}') == (None, True)


def test_mock_acceptance_is_research_only_and_stage_counts():
    cases = (("r", RULE_TEXT, RULE_FIELDS), ("p", TEXT, FIELDS))
    rows = evaluate(cases, lambda _: reply(raw()), lambda *_: reply(json.dumps(APPROVE)))
    assert rows[1]["J"] == FIELDS
    assert rows[1]["status"] == "review_supported_research_only"
    s = summary(rows)
    assert s["arms"]["R"]["positive_exact"] == 1
    assert s["arms"]["J"]["positive_exact"] == 2
    assert s["stages"]["proposal"]["calls"] == s["stages"]["review"]["calls"] == 1
    assert s["stages"]["review"]["input_tokens"] == 10
    assert s["verdict"] == "EXPLORATORY_ONLY"


def test_abstention_and_bad_proposal_do_not_call_review():
    cases = (("p", TEXT, FIELDS),)
    def forbidden(*_):
        pytest.fail("review must not run")
    for packet, expected in [('{"claim":null}', "abstain"), ('{}', "malformed_proposal")]:
        row, = evaluate(cases, lambda _: reply(packet), forbidden)
        assert row["status"] == expected
        assert row["J"] is None


def test_article_metric_never_changes_literal_scoring():
    gold = ("replace", "vestíbulo central", TARGET, FIELDS[3])
    article = ("replace", "el vestíbulo central", TARGET, FIELDS[3])
    assert article != gold and article_match(article, gold)
    assert not article_match(article, ("assert", gold[1], None, gold[3]))
    assert not article_match(article, (*gold[:3], "2026-09-19T10:00:00+00:00"))
    assert not article_match(("assert", "el sur", None, gold[3]), ("assert", "sur", None, gold[3]))


def test_model_prompts_use_schema_full_context_and_no_gold(tmp_path):
    calls = []
    def request(path, payload=None):
        calls.append((path, payload))
        if path == "/api/tags":
            return {"models": [{"name": "local:tag", "digest": "a" * 64}]}
        assert payload["options"] == OPTIONS and payload["stream"] is False
        if payload["format"] == PROPOSAL_SCHEMA:
            assert payload["prompt"] == EXTRACT_PROMPT + json.dumps(TEXT, ensure_ascii=False)
            response = raw()
        else:
            assert payload["format"] == REVIEW_SCHEMA
            body = json.loads(payload["prompt"][len(REVIEW_PROMPT):])
            assert set(body) == {"original", "hypothesis"} and body["original"] == TEXT
            response = json.dumps(APPROVE)
        return {"done": True, "model": "local:tag", "response": response,
                "prompt_eval_count": 12, "eval_count": 8}
    path = tmp_path / "report.json"
    result = run_local((("p", TEXT, FIELDS),), "local:tag", path, request)
    assert [p for p, _ in calls] == ["/api/tags", "/api/generate", "/api/generate", "/api/tags"]
    assert result["summary"]["verdict"] == "EXPLORATORY_ONLY"
    assert result["digest"] == "a" * 64
    with pytest.raises(FileExistsError):
        run_local((("p", TEXT, FIELDS),), "local:tag", path, request)


@pytest.mark.parametrize("change_digest", [True, False])
def test_bad_run_writes_no_report(tmp_path, change_digest):
    tags = 0
    def request(path, payload=None):
        nonlocal tags
        if path == "/api/tags":
            tags += 1
            return {"models": [{"name": "local:tag", "digest": ("a" if tags == 1 else "b") * 64}]}
        if not change_digest:
            raise OSError("network")
        return {"done": True, "model": "local:tag", "response": '{"claim":null}'}
    path = tmp_path / "report.json"
    with pytest.raises((OSError, ValueError)):
        run_local((("p", TEXT, FIELDS),), "local:tag", path, request)
    assert not path.exists()
