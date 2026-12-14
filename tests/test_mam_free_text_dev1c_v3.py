"""Offline contracts for DEV1c. Mock replies are not a model score."""
import json

import pytest

from observatory.mam_free_text_dev1c import (
    OPTIONS, PROMPT, Reply, evaluate, fields, parse_reply, run_local, summary,
)
from tests.mam_free_text_dev1c_fixture import A, CASES, T


def answer(text, gold):
    if gold is None:
        return json.dumps({"claim": None})
    action, value, target, effective = gold
    return json.dumps({"claim": dict(action=action, value=value, target=target,
                                     effective=effective, quote=text)})


def test_fixture_and_existing_rules_are_measured_without_model():
    assert len({key for key, _, _ in CASES}) == len(CASES) == 24
    rows = evaluate(CASES, lambda _: Reply('{"claim":null}', 0))
    result = summary(rows)
    assert result["arms"]["R"]["positive_total"] == 12
    assert result["arms"]["R"]["positive_exact"] == 4
    assert result["arms"]["R"]["negative_rejected"] == 12
    assert result["arms"]["P"]["positive_exact"] == 0
    assert result["arms"]["P"]["negative_rejected"] == 12
    assert result["gate"] == "NO_GO"
    assert result["malformed"] == 0
    assert result["input_tokens"] is None


def test_oracle_mock_is_only_a_harness_control():
    # Deliberately fake ideal replies: this is NOT a model result.
    lookup = {text: gold for _, text, gold in CASES}
    rows = evaluate(CASES, lambda text: Reply(answer(text, lookup[text]), 0, 10, 5))
    result = summary(rows)
    assert result["arms"]["P"]["positive_exact"] == 12
    assert result["arms"]["P"]["negative_rejected"] == 12
    assert result["arms"]["P"]["paired_positive_gains_vs_R"] == 8
    assert result["arms"]["V"]["positive_exact"] == 4
    assert result["verified_lost_exact_proposals"] == 8
    assert result["gate"] == "GO_to_independent_DEV"
    assert result["input_tokens"] == 240
    assert result["output_tokens"] == 120


def test_exact_quote_is_not_semantic_truth():
    _, original, _ = CASES[12]  # conditional, gold None
    wrong = ("assert", "patio este", None, T)
    parsed = parse_reply(answer(original, wrong), original)
    assert fields(parsed.proposal) == wrong
    rows = evaluate((CASES[12],), lambda _: Reply(answer(original, wrong), 0))
    result = summary(rows)
    assert result["arms"]["P"]["negative_false_claim"] == 1
    assert result["arms"]["V"]["negative_rejected"] == 1
    assert result["gate"] == "NO_GO"


@pytest.mark.parametrize("change", [
    {"action": "approve"}, {"target": "old one"}, {"value": None},
    {"effective": "2026-09-18T10:00"}, {"effective": "2026-09-31T10:00Z"},
    {"effective": "2026-09-18T10:00+00:99"}, {"quote": "invented"},
    {"quote": ""}, {"action": "assert"},
])
def test_bad_structure_rejected(change):
    original = CASES[2][1]
    packet = json.loads(answer(original, CASES[2][2]))
    packet["claim"].update(change)
    parsed = parse_reply(json.dumps(packet), original)
    assert parsed.malformed and parsed.proposal is None


def test_ambiguous_quote_and_duplicate_json_key():
    packet = answer("texto", ("assert", "norte", None, T))
    assert parse_reply(packet, "texto texto").malformed
    assert parse_reply('{"claim":null,"claim":null}', "texto").malformed
    assert parse_reply('{"claim":null,"note":"extra"}', "texto").malformed
    assert not parse_reply('{"claim":null}', "texto").malformed


def test_offset_normalizes_and_exact_span_is_recovered():
    original = "Acta: texto definitivo."
    raw = answer("texto definitivo", ("revoke", None, A, "2026-09-18T12:00+02:00"))
    parsed = parse_reply(raw, original)
    assert fields(parsed.proposal) == ("revoke", None, A, T)
    c = parsed.proposal
    assert original[c.start:c.end] == "texto definitivo"


def fake_request(text, *, changed=False, failing=False):
    calls = []

    def request(path, payload=None):
        calls.append((path, payload))
        if path == "/api/tags":
            count = sum(p == "/api/tags" for p, _ in calls)
            digest = "b" * 64 if changed and count > 1 else "a" * 64
            return {"models": [{"name": "local:tag", "digest": digest}]}
        assert path == "/api/generate"
        assert payload["model"] == "local:tag" and payload["options"] == OPTIONS
        assert payload["stream"] is False
        assert payload["prompt"] == PROMPT + json.dumps(text, ensure_ascii=False)
        if failing:
            raise OSError("fake failure")
        return {"done": True, "model": "local:tag", "response": '{"claim":null}',
                "prompt_eval_count": 20, "eval_count": 5}

    return calls, request


def test_loopback_runner_pins_digest_and_never_overwrites(tmp_path):
    case = CASES[0]
    calls, request = fake_request(case[1])
    path = tmp_path / "report.json"
    result = run_local((case,), "local:tag", path, request)
    assert [p for p, _ in calls] == ["/api/tags", "/api/generate", "/api/tags"]
    assert result["digest"] == "a" * 64
    assert result["summary"]["input_tokens"] == 20
    assert json.loads(path.read_text(encoding="utf-8"))["kind"] == result["kind"]
    with pytest.raises(FileExistsError):
        run_local((case,), "local:tag", path, request)


@pytest.mark.parametrize("changed,failing", [(True, False), (False, True)])
def test_bad_run_does_not_publish_report(tmp_path, changed, failing):
    case = CASES[0]
    _, request = fake_request(case[1], changed=changed, failing=failing)
    path = tmp_path / "report.json"
    with pytest.raises((ValueError, OSError)):
        run_local((case,), "local:tag", path, request)
    assert not path.exists()
