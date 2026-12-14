"""Offline DEV1e contracts (E0). Mocked replies show wiring, never semantic accuracy."""
import json
import re
import uuid

import pytest

import observatory.mam_dev1d as dev1d
import observatory.mam_dev1e as dev1e
from observatory.mam_dev1e import (
    ACTIONS, CODE_PATH, DIGEST, EXTRACT_PROMPT, ISO_PATTERN, MODEL, NEGATIVE_CATEGORIES, OPTIONS,
    PROPOSAL_SCHEMA, REVIEW_PROMPT, REVIEW_SCHEMA, SCHEMA_HEADER, TEMPLATE_HEADER, TEMPLATES,
    UUID_PATTERN, clopper_pearson, e2_decision, e3_gate, lf_sha256, one_sided_upper, run_cli,
    run_stage, sign_test, validate_bank,
)
from observatory.mam_free_text_dev1c import ISO_RE, UUID_RE
from tests.mam_dev1e_controls_fixture import CONTROLS, T, U1, U2
from tests.mam_free_text_dev1c_fixture import A, B, CASES as DEV1C_CASES

APPROVE = {key: "supported" for key in dev1d.KEYS}
TEXTS = {cid: text for cid, text, _ in CONTROLS}


def claim(action, value, target, effective, intent, act, value_q, target_q, time_q):
    return json.dumps({"claim": {
        "action": action, "value": value, "target": target, "effective": effective,
        "evidence": {"intent": intent, "action": act, "value": value_q, "target": target_q, "time": time_q},
    }}, ensure_ascii=False)


GOOD = {
    TEXTS["c01"]: claim("assert", "auditorio norte", None, "2026-10-05T09:00:00Z",
                        "Decisión firme del comité", "se celebrará en el auditorio norte",
                        "auditorio norte", None, "5 de octubre de 2026 a las 09:00, hora UTC"),
    TEXTS["c02"]: claim("replace", "almacén sur", U1, "2026-10-05T11:00:00+02:00", "Acta aprobada",
                        f"se anula la decisión {U1} y en su lugar el material se guardará en el almacén sur",
                        "almacén sur", U1, "5 de octubre de 2026 a las 11:00 +02:00"),
    TEXTS["c03"]: claim("revoke", None, U2, "2026-10-05T04:00:00-05:00", "Resolución definitiva",
                        "queda revocada, sin ninguna alternativa", None, U2,
                        "5 de octubre de 2026 a las 04:00 -05:00"),
}


def fake_ollama(proposals=GOOD, verdict=APPROVE, *, digests=(DIGEST,), prompt_tokens=1200,
                proposal_reason="stop", review_reason="stop", on_generate=None, fail=False):
    state = {"tags": 0, "generate": 0, "prompts": [], "reviewed": []}

    def request(path, payload=None):
        if path == "/api/tags":
            digest = digests[min(state["tags"], len(digests) - 1)]
            state["tags"] += 1
            return {"models": [{"name": MODEL, "digest": digest}]}
        state["generate"] += 1
        state["prompts"].append(payload["prompt"])
        if fail:
            raise OSError("connection refused")
        if on_generate:
            on_generate(state["generate"])
        assert payload["options"] == OPTIONS and payload["stream"] is False
        if payload["format"] == PROPOSAL_SCHEMA:
            assert payload["prompt"].startswith(EXTRACT_PROMPT)
            original = json.loads(payload["prompt"][len(EXTRACT_PROMPT):])
            response, reason = proposals.get(original, '{"claim":null}'), proposal_reason
        else:
            assert payload["format"] == REVIEW_SCHEMA and payload["prompt"].startswith(REVIEW_PROMPT)
            body = json.loads(payload["prompt"][len(REVIEW_PROMPT):])
            assert set(body) == {"original", "hypothesis"}
            state["reviewed"].append(body["original"])
            response, reason = json.dumps(verdict), review_reason
        return {"done": True, "model": MODEL, "response": response, "prompt_eval_count": prompt_tokens,
                "eval_count": 40, "done_reason": reason}

    return request, state


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "server.log"
    path.write_text("time=startup level=INFO msg=ready\n", encoding="utf-8")
    return path


def append(path, line):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


# 1. C1: patterns -------------------------------------------------------------------------

def _patterns(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "pattern":
                yield value
            else:
                yield from _patterns(value)
    elif isinstance(node, list):
        for value in node:
            yield from _patterns(value)


def test_every_schema_pattern_is_anchored_and_grammar_safe():
    found = list(_patterns(PROPOSAL_SCHEMA)) + list(_patterns(REVIEW_SCHEMA))
    assert set(found) == {UUID_PATTERN, ISO_PATTERN}
    for pattern in found:
        assert pattern.startswith("^") and pattern.endswith("$")
        for forbidden in ("\\d", "(?:", "(?=", "(?!", "(?<", "(?i"):
            assert forbidden not in pattern


ISO_CASES = [
    "2026-09-18T10:00Z", "2026-09-18T10:00:00Z", "2026-09-18T10:00:00+02:00", "2026-09-18T10:00-05:00",
    "2026-09-18T10:00+14:00", "2026-09-18T10:00+13:59", "2026-09-18T10:00+00:00", "2026-09-31T10:00Z",
    "2026-09-18T10:00+14:01", "2026-09-18T10:00+15:00", "2026-09-18T10:00+1:00", "2026-09-18T10:00:00+0200",
    "2026-09-18 10:00Z", "2026-09-18T10:00", "2026-09-18T10:00:00", "2026-9-18T10:00Z", "2026-09-18T10:00z",
    "2026-09-18T10:00:00.5Z", "x2026-09-18T10:00Z", "2026-09-18T10:00Zx", "2026-09-18T10:00Z\n", "",
]
UUID_CASES = [
    A, B, U1, U2, "00000000-0000-0000-0000-000000000000", A.upper(), A[:-1], A + "0", "{" + A + "}",
    A.replace("-", ""), A + "\n", " " + A, "g" + A[1:], "",
]


@pytest.mark.parametrize("text", ISO_CASES)
def test_iso_pattern_matches_dev1c_regex_on_ascii(text):
    assert (re.fullmatch(ISO_PATTERN, text) is not None) == (ISO_RE.fullmatch(text) is not None)


@pytest.mark.parametrize("text", UUID_CASES)
def test_uuid_pattern_matches_dev1c_regex(text):
    assert (re.fullmatch(UUID_PATTERN, text) is not None) == (UUID_RE.fullmatch(text) is not None)


def test_known_divergence_is_only_stricter_on_non_ascii_digits():
    # DEV1c's \d also matches non-ASCII digits; the grammar class [0-9] does not. Stricter
    # generation is safe: parse_hypothesis still validates with ISO_RE and fromisoformat.
    fullwidth = "２０２６-０９-１８T１０:００Z"
    assert ISO_RE.fullmatch(fullwidth) and not re.fullmatch(ISO_PATTERN, fullwidth)


def test_schemas_and_options_differ_from_dev1d_only_in_patterns():
    restored = json.loads(json.dumps(PROPOSAL_SCHEMA).replace(
        json.dumps(UUID_PATTERN)[1:-1], json.dumps(UUID_RE.pattern)[1:-1]).replace(
        json.dumps(ISO_PATTERN)[1:-1], json.dumps(ISO_RE.pattern)[1:-1]))
    assert restored == dev1d.PROPOSAL_SCHEMA and PROPOSAL_SCHEMA != dev1d.PROPOSAL_SCHEMA
    assert REVIEW_SCHEMA is dev1d.REVIEW_SCHEMA
    assert OPTIONS == {"temperature": 0, "seed": 314, "num_predict": 512, "num_ctx": 4096}
    assert dev1e.evaluate is dev1d.evaluate and dev1e.summary is dev1d.summary


# 2. C2/C3: prompts -------------------------------------------------------------------------

def test_extract_prompt_shows_schema_and_four_equal_templates():
    lines = EXTRACT_PROMPT.split("\n")
    assert lines[0] + "\n" == SCHEMA_HEADER
    assert json.loads(lines[1]) == PROPOSAL_SCHEMA
    assert lines[2] + "\n" == TEMPLATE_HEADER
    shown = [json.loads(line) for line in lines[3:7]]
    assert shown == list(TEMPLATES)
    assert [t["claim"]["action"] for t in shown[:3]] == ["assert", "replace", "revoke"]
    assert shown[3] == {"claim": None}
    assert EXTRACT_PROMPT.endswith(dev1d.EXTRACT_PROMPT)
    assert EXTRACT_PROMPT.endswith("Texto original (cadena JSON):\n")


def test_review_prompt_is_dev1d_literal_with_its_schema():
    lines = REVIEW_PROMPT.split("\n")
    assert lines[0] + "\n" == SCHEMA_HEADER and json.loads(lines[1]) == REVIEW_SCHEMA
    assert REVIEW_PROMPT.endswith(dev1d.REVIEW_PROMPT)


@pytest.mark.parametrize("template", TEMPLATES[:3])
def test_copied_templates_fail_closed(template):
    text = TEXTS["c02"]
    assert dev1d.parse_hypothesis(json.dumps(template, ensure_ascii=False), text) == (None, True)


def test_null_template_is_an_abstention():
    assert dev1d.parse_hypothesis(json.dumps(TEMPLATES[3]), TEXTS["c01"]) == (None, False)


# 3. Controls fixture and no leakage -------------------------------------------------------

def test_controls_are_new_unambiguous_and_rules_abstain():
    assert [g is None for _, _, g in CONTROLS] == [False, False, False, True]
    old = {text for _, text, _ in DEV1C_CASES}
    for _, text, _ in CONTROLS:
        assert A not in text and B not in text and text not in old
    asked = []
    dev1d.evaluate(CONTROLS, lambda t: asked.append(t) or dev1d.Reply('{"claim":null}', 0), None)
    assert asked == [text for _, text, _ in CONTROLS]
    for text, raw in GOOD.items():
        hypothesis, bad = dev1d.parse_hypothesis(raw, text)
        assert not bad and hypothesis.fields() == next(g for _, t, g in CONTROLS if t == text)


def test_controls_stage_passes_with_live_mock_and_never_leaks_gold(tmp_path, log):
    request, state = fake_ollama()
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert report["verdict"] == "E1_PASS"
    assert report["decision"]["positive_live"] == 3
    assert report["summary"]["arms"]["J"]["positive_exact"] == 3
    assert state["reviewed"] == [TEXTS["c01"], TEXTS["c02"], TEXTS["c03"]]
    extraction = [p for p in state["prompts"] if p.startswith(EXTRACT_PROMPT)]
    assert len(extraction) == 4 and all(T not in prompt for prompt in extraction)
    assert all(r["proposal"]["done_reason"] == "stop" for r in report["rows"])
    assert state["tags"] == 2
    saved = json.loads((tmp_path / "e1.json").read_text(encoding="utf-8"))
    assert saved["verdict"] == "E1_PASS" and saved["digest"] == DIGEST


def test_controls_stop_when_model_still_abstains(tmp_path, log):
    request, _ = fake_ollama(proposals={})
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert report["verdict"] == "STOP_HARNESS"
    assert report["decision"]["positive_live"] == 0 and report["decision"]["parseable_reviews"] == 0


def test_reviewer_uncertain_never_promotes(tmp_path, log):
    request, _ = fake_ollama(verdict={**APPROVE, "time": "uncertain"})
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert all(r["J"] is None for r in report["rows"])
    assert report["extras"]["reviewer"]["counts"] == {"exact_rejected": 3}
    assert report["verdict"] == "E1_PASS"  # liveness only: the reviewer answered


# 4. C4: guards ----------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    "WARNING: JSON schema conversion was incomplete: pattern x is not supported",
    "time=t level=WARN msg=\"truncating input prompt\" limit=4096",
    "level=ERROR msg=\"failed to parse grammar\"",
])
def test_log_alarm_after_first_call_aborts_without_scoring(tmp_path, log, line):
    request, state = fake_ollama(on_generate=lambda n: append(log, line) if n == 1 else None)
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert report["verdict"] == "HARNESS_INVALID" and "Ollama log alarm" in report["reason"]
    assert "summary" not in report and "rows" not in report
    assert state["generate"] == 1 and report["calls_completed"] == 1


def test_alarm_split_across_reads_is_still_seen(tmp_path, log):
    def write(n):
        with log.open("a", encoding="utf-8") as handle:
            handle.write("WARNING: JSON schema conv" if n == 1 else "ersion was incomplete\n" if n == 2 else "")
    request, _ = fake_ollama(on_generate=write)
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert report["verdict"] == "HARNESS_INVALID"


def test_log_rotation_invalidates(tmp_path, log):
    def rotate(n):
        if n == 2:
            log.unlink()
            log.write_text("", encoding="utf-8")
    request, _ = fake_ollama(on_generate=rotate)
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert report["verdict"] == "HARNESS_INVALID" and "rotated" in report["reason"]


@pytest.mark.parametrize("tokens", [OPTIONS["num_ctx"] - OPTIONS["num_predict"] + 1, None])
def test_prompt_that_may_not_fit_context_invalidates(tmp_path, log, tokens):
    request, _ = fake_ollama(prompt_tokens=tokens)
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    assert report["verdict"] == "HARNESS_INVALID" and "num_ctx" in report["reason"]


def test_prompt_at_context_limit_is_accepted(tmp_path, log):
    request, _ = fake_ollama(prompt_tokens=OPTIONS["num_ctx"] - OPTIONS["num_predict"])
    assert run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)["verdict"] == "E1_PASS"


def test_truncated_proposal_counts_as_malformed_and_is_reported(tmp_path, log):
    request, _ = fake_ollama(proposal_reason="length")
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    rows = report["rows"]
    assert all(r["H"] is None and r["J"] is None for r in rows)
    assert [r["status"] for r in rows] == ["truncated_proposal"] * 4
    assert report["summary"]["malformed_proposals"] == 4
    assert report["extras"]["truncated_rows"] == 4 and report["extras"]["done_reasons"] == {"length": 4, "stop": 3}
    assert report["verdict"] == "STOP_HARNESS"


def test_truncated_review_never_promotes(tmp_path, log):
    request, _ = fake_ollama(review_reason="length")
    report = run_stage("controls", CONTROLS, tmp_path / "e1.json", log, request=request)
    positives = report["rows"][:3]
    assert [r["status"] for r in positives] == ["truncated_review"] * 3
    assert all(r["H"] == r["gold"] and r["J"] is None and r["malformed_review"] for r in positives)
    assert report["verdict"] == "STOP_HARNESS"


@pytest.mark.parametrize("kwargs,reason", [
    ({"digests": (DIGEST, "b" * 64)}, "digest changed"),
    ({"fail": True}, "connection refused"),
])
def test_runtime_failures_write_only_an_unscored_record(tmp_path, log, kwargs, reason):
    request, _ = fake_ollama(**kwargs)
    path = tmp_path / "e1.json"
    report = run_stage("controls", CONTROLS, path, log, request=request)
    assert report["verdict"] == "HARNESS_INVALID" and reason in report["reason"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "rows" not in saved and "summary" not in saved


def test_preconditions_fail_before_any_call_or_file(tmp_path, log):
    request, state = fake_ollama(digests=("c" * 64,))
    with pytest.raises(ValueError, match="digest"):
        run_stage("controls", CONTROLS, tmp_path / "a.json", log, request=request)
    with pytest.raises(ValueError, match="log not found"):
        run_stage("controls", CONTROLS, tmp_path / "b.json", tmp_path / "missing.log", request=request)
    existing = tmp_path / "c.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_stage("controls", CONTROLS, existing, log, request=request)
    assert state["generate"] == 0 and existing.read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


def test_cli_checks_model_frozen_code_and_sealed_bank(tmp_path, log, monkeypatch):
    request, _ = fake_ollama()
    good = lf_sha256(CODE_PATH)
    base = ["--model", MODEL, "--ollama-log", str(log), "--code-sha256", good]
    report = run_cli(["--stage", "controls", "--output", str(tmp_path / "e1.json")] + base, request)
    assert report["verdict"] == "E1_PASS" and report["code_sha256"] == good
    with pytest.raises(ValueError, match="fixes the model"):
        run_cli(["--stage", "controls", "--output", str(tmp_path / "x.json"), "--model", "other",
                 "--ollama-log", str(log), "--code-sha256", good], request)
    with pytest.raises(ValueError, match="frozen"):
        run_cli(["--stage", "controls", "--output", str(tmp_path / "x.json"), "--model", MODEL,
                 "--ollama-log", str(log), "--code-sha256", "0" * 64], request)
    bank = tmp_path / "bank.py"
    bank.write_text("CASES = ()\nANNOTATOR_B = False\n", encoding="utf-8")
    monkeypatch.setattr(dev1e, "BANK_PATH", bank)
    with pytest.raises(ValueError, match="sealed"):
        run_cli(["--stage", "bank", "--output", str(tmp_path / "x.json"), "--bank-sha256", "0" * 64] + base,
                request)
    monkeypatch.setattr(dev1e, "BANK_PATH", tmp_path / "absent.py")
    with pytest.raises(ValueError, match="missing"):
        run_cli(["--stage", "bank", "--output", str(tmp_path / "x.json"), "--bank-sha256", "0" * 64] + base,
                request)
    assert not (tmp_path / "x.json").exists()


def test_lf_sha256_ignores_checkout_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert lf_sha256(lf) == lf_sha256(crlf)


# 6. Bank ------------------------------------------------------------------------------------

def synthetic_bank():
    """Structurally valid stand-in. It is NOT the bank and says nothing about quality."""
    cases = []
    tags = (("iso",), ("natural",), ("offset_non_utc",))
    registers = ("acta", "correo", "chat", "nota")
    effective = "2026-10-05T09:00:00+00:00"
    for a, action in enumerate(ACTIONS):
        for i in range(16):
            n = a * 16 + i
            uid = str(uuid.UUID(int=n + 1))
            value = None if action == "revoke" else f"sala {n:02d}"
            target = None if action == "assert" else uid
            body = {"assert": f"se elige la {value}", "replace": f"se sustituye {uid} por la {value}",
                    "revoke": f"se revoca {uid}"}[action]
            meta = {"stratum": action, "time": tags[i % 3], "register": registers[i % 4],
                    "origin": "human", "initial_agreement": True}
            cases.append((f"{action}{i:02d}", f"Decisión definitiva {n:02d}: {body} desde las 09:00 UTC.",
                          (action, value, target, effective), meta))
    for c, category in enumerate(NEGATIVE_CATEGORIES):
        for i in range(8):
            meta = {"stratum": category, "time": (), "register": "chat", "origin": "assisted:otro-modelo",
                    "initial_agreement": i != 0}
            cases.append((f"n{c}{i}", f"Nota {c}-{i}: ¿y si cambiamos de sala?", None, meta))
    return cases


def test_synthetic_bank_shape_is_valid():
    validate_bank(tuple(synthetic_bank()), True)


def _mutate(index, *, text=None, gold=..., meta=None, cid=None):
    cases = synthetic_bank()
    old_id, old_text, old_gold, old_meta = cases[index]
    cases[index] = (cid or old_id, old_text if text is None else text,
                    old_gold if gold is ... else gold, {**old_meta, **(meta or {})})
    return tuple(cases)


@pytest.mark.parametrize("cases,message", [
    (tuple(synthetic_bank()[:-1]), "96 cases"),
    (_mutate(1, cid="assert00"), "duplicate"),
    (_mutate(0, text="x" * 601), "600"),
    (_mutate(90, text="Nota con " + A), "DEV1c"),
    (_mutate(91, text=DEV1C_CASES[0][1]), "DEV1c"),
    (_mutate(0, gold=("assert", "otra cosa", None, "2026-10-05T09:00:00+00:00")), "literal"),
    (_mutate(16, gold=("replace", "sala 16", str(uuid.UUID(int=999)), "2026-10-05T09:00:00+00:00")), "UUID"),
    (_mutate(32, gold=("revoke", "algo", str(uuid.UUID(int=33)), "2026-10-05T09:00:00+00:00")), "revoke value"),
    (_mutate(0, gold=("assert", "sala 00", None, "2026-10-05T11:00:00+02:00")), "effective"),
    (_mutate(0, gold=("replace", "sala 00", None, "2026-10-05T09:00:00+00:00")), "positive gold"),
    (_mutate(50, gold=("assert", "x", None, "2026-10-05T09:00:00+00:00")), "negative gold"),
    (_mutate(0, meta={"origin": "assisted:llama3.1:8b"}), "origin"),
    (_mutate(0, meta={"stratum": "otra"}), "unknown stratum"),
    (_mutate(0, meta={"initial_agreement": "sí"}), "initial_agreement"),
])
def test_bank_violations_are_rejected(cases, message):
    with pytest.raises(ValueError, match=message):
        validate_bank(cases, True)


def test_bank_quotas_and_annotator_flag_are_enforced():
    cases = [(c[0], c[1], c[2], {**c[3], "time": ("iso",), "register": "acta"}) if c[2] else c
             for c in synthetic_bank()]
    with pytest.raises(ValueError, match="natural") as error:
        validate_bank(tuple(cases), True)
    assert "registers" in str(error.value)
    with pytest.raises(ValueError, match="ANNOTATOR_B"):
        validate_bank(tuple(synthetic_bank()), "yes")


def test_bank_stage_reports_strata_and_agreement(tmp_path, log):
    request, _ = fake_ollama(proposals={})
    bank = tuple(synthetic_bank())
    report = run_stage("bank", bank, tmp_path / "e3.json", log, request=request, annotator_b=False)
    assert report["verdict"] in {"NO_GO", "PROVISIONAL"}
    assert report["decision"]["annotator_b"] is False
    assert set(report["extras"]["by_stratum"]) == set(ACTIONS) | set(NEGATIVE_CATEGORIES)
    assert report["extras"]["initial_agreement"]["n"] == 90
    assert all("meta" in r for r in report["rows"])


# 7. Stop rules and gate ---------------------------------------------------------------------

G = ("assert", "sala", None, "2026-10-05T09:00:00+00:00")
WRONG = ("assert", "otra", None, "2026-10-05T09:00:00+00:00")


def row(gold, R=None, J=None, *, model=True, review=False, malformed=False, live=None):
    call = {"raw": "", "seconds": 0.1, "input_tokens": 10, "output_tokens": 5, "done_reason": "stop"}
    return {"id": "x", "gold": gold, "R": R, "H": J if model else R, "J": J if model else R,
            "proposal": dict(call) if model else None, "review": dict(call) if review else None,
            "hypothesis": {"h": 1} if (live if live is not None else J is not None and model) else None,
            "verdicts": None, "malformed_proposal": malformed, "malformed_review": False,
            "truncated": False, "status": "x"}


def test_e2_stop_rules():
    base = [row(G, R=G, model=False) for _ in range(4)] + [row(None) for _ in range(12)]
    live = [row(G, J=G, review=True) for _ in range(4)] + [row(G) for _ in range(4)]
    assert e2_decision(base + live)["verdict"] == "E2_CONTINUE"
    fewer = [row(G, J=G, review=True) for _ in range(3)] + [row(G) for _ in range(5)]
    assert e2_decision(base + fewer)["verdict"] == "E2_STOP"
    wrong = base[:4] + [row(None, J=WRONG, review=True) for _ in range(3)] + base[7:] + live
    assert e2_decision(wrong)["verdict"] == "E2_STOP"
    rule_wrong = [row(G, R=WRONG, model=False) for _ in range(3)] + base[4:] + live
    assert e2_decision(rule_wrong)["verdict"] == "E2_CONTINUE"


def gate_rows(gains=8, model_wrong=0, rule_wrong=0, malformed=0):
    rows = [row(G, J=G, review=True) for _ in range(gains)]
    rows += [row(G) for _ in range(8 - gains)] if gains < 8 else []
    rows += [row(G, R=WRONG, model=False) for _ in range(rule_wrong)]
    rows += [row(G, R=G, model=False) for _ in range(48 - len(rows))]
    rows += [row(None, J=WRONG, review=True) for _ in range(model_wrong)]
    rows += [row(None, malformed=i < malformed) for i in range(48 - model_wrong)]
    return rows


@pytest.mark.parametrize("kwargs,annotator_b,verdict", [
    ({}, True, "GO_DEV2_RESEARCH_ARM"),
    ({}, False, "PROVISIONAL"),
    ({"gains": 7}, True, "NO_GO"),
    ({"model_wrong": 1}, True, "NO_GO"),
    ({"rule_wrong": 2}, True, "GO_DEV2_RESEARCH_ARM"),
    ({"malformed": 6}, True, "GO_DEV2_RESEARCH_ARM"),
    ({"malformed": 7}, True, "HARNESS_INVALID"),
])
def test_e3_gate(kwargs, annotator_b, verdict):
    assert e3_gate(gate_rows(**kwargs), annotator_b)["verdict"] == verdict


def test_gate_counts_r_inherited_errors_apart():
    rows = gate_rows(rule_wrong=2)
    assert dev1e.rule_path_wrong(rows) == 2 and dev1e.model_path_wrong(rows, "J") == 0


# Statistics used in the report --------------------------------------------------------------

def test_statistics_match_protocol_figures():
    assert sign_test(8, 0) == pytest.approx(0.0078125)
    assert sign_test(3, 1) == pytest.approx(0.625)
    assert one_sided_upper(0, 48) == pytest.approx(0.0605, abs=5e-4)
    assert clopper_pearson(0, 48)[1] == pytest.approx(0.0740, abs=5e-4)
    low, high = clopper_pearson(4, 12)
    assert low == pytest.approx(0.0992, abs=5e-4) and high == pytest.approx(0.6511, abs=5e-4)
