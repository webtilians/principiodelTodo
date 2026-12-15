"""DEV1e: DEV1d with its two harness defects corrected. Research only, never Claims.

Protocol: docs/MAM_V1_DEV1E_PROTOCOL_2026-12-14.md. The only changes versus DEV1d are
C1-C4: grammar-safe anchored patterns, the schemas shown in the prompts, and Ollama
log / truncation / context guards. DEV1d's evaluate, parse_hypothesis, parse_review
and summary are reused unchanged, as are DEV1c's metrics. CI uses mocked replies only.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib
import json
from math import comb
from pathlib import Path
import re
import sys
import time

from observatory.mam_dev1d import (
    EXTRACT_PROMPT as DEV1D_EXTRACT_PROMPT, KEYS, NULL_SCHEMA, OPTIONS,
    REVIEW_PROMPT as DEV1D_REVIEW_PROMPT, REVIEW_SCHEMA, TEXT_SCHEMA, _object, evaluate, summary,
)
from observatory.mam_free_text_dev1c import UUID_RE, Reply, _local_json, metrics, model_digest

PROTOCOL = "docs/MAM_V1_DEV1E_PROTOCOL_2026-12-14.md"
MODEL = "llama3.1:8b"
DIGEST = "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e"
CODE_PATH = Path(__file__).resolve()
BANK_MODULE = "tests.mam_dev1e_bank_fixture"
BANK_PATH = CODE_PATH.parents[1] / "tests" / "mam_dev1e_bank_fixture.py"

# C1. Anchored, in the subset the JSON-schema-to-grammar converter applies: explicit
# classes, plain groups, no (?:, lookarounds or inline flags. On ASCII input they accept
# exactly what DEV1c's UUID_RE / ISO_RE accept with fullmatch; Python validation is unchanged.
UUID_PATTERN = "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
ISO_PATTERN = ("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-9]{2})?"
               "(Z|[+-](0[0-9]|1[0-3]):[0-5][0-9]|[+-]14:00)$")
UUID_SCHEMA = {"type": "string", "pattern": UUID_PATTERN}
TIME_SCHEMA = {"type": "string", "pattern": ISO_PATTERN}


def _claim_schema(action):
    # Same shape as DEV1d's _claim_schema; only the two patterns differ.
    value = NULL_SCHEMA if action == "revoke" else {"type": "string", "minLength": 1, "maxLength": 100}
    target = NULL_SCHEMA if action == "assert" else UUID_SCHEMA
    evidence = _object({
        "intent": TEXT_SCHEMA, "action": TEXT_SCHEMA,
        "value": NULL_SCHEMA if action == "revoke" else TEXT_SCHEMA,
        "target": NULL_SCHEMA if action == "assert" else TEXT_SCHEMA,
        "time": TEXT_SCHEMA,
    })
    return _object({"action": {"type": "string", "enum": [action]}, "value": value,
                    "target": target, "effective": TIME_SCHEMA, "evidence": evidence})


PROPOSAL_SCHEMA = _object({"claim": {"anyOf": [NULL_SCHEMA] + [
    _claim_schema(action) for action in ("assert", "replace", "revoke")]}})


def _compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# C2. Four abstract templates of equal weight. Markers never occur in an original, so a
# copied marker fails parse_hypothesis (quote not found) and counts as malformed.
_QUOTE = "<cita exacta del texto>"
TEMPLATES = (
    {"claim": {"action": "assert", "value": "<valor literal>", "target": None,
               "effective": "<ISO 8601 con offset>",
               "evidence": {"intent": _QUOTE, "action": _QUOTE,
                            "value": "<cita exacta que contiene el valor>", "target": None,
                            "time": "<cita exacta con fecha, hora y zona>"}}},
    {"claim": {"action": "replace", "value": "<valor literal>", "target": "<UUID del texto>",
               "effective": "<ISO 8601 con offset>",
               "evidence": {"intent": _QUOTE, "action": _QUOTE,
                            "value": "<cita exacta que contiene el valor>",
                            "target": "<cita exacta que contiene el UUID>",
                            "time": "<cita exacta con fecha, hora y zona>"}}},
    {"claim": {"action": "revoke", "value": None, "target": "<UUID del texto>",
               "effective": "<ISO 8601 con offset>",
               "evidence": {"intent": _QUOTE, "action": _QUOTE, "value": None,
                            "target": "<cita exacta que contiene el UUID>",
                            "time": "<cita exacta con fecha, hora y zona>"}}},
    {"claim": None},
)
SCHEMA_HEADER = "Esquema JSON obligatorio de la respuesta, el mismo que se aplica al generar:\n"
TEMPLATE_HEADER = ("Formas posibles de la respuesta; los marcadores <...> se sustituyen por datos "
                   "del texto y nunca se copian:\n")
# The block goes before DEV1d's literal prompt so the original stays last, right after
# DEV1d's closing "Texto original (cadena JSON):".
EXTRACT_PROMPT = (SCHEMA_HEADER + _compact(PROPOSAL_SCHEMA) + "\n" + TEMPLATE_HEADER
                  + "\n".join(_compact(t) for t in TEMPLATES) + "\n" + DEV1D_EXTRACT_PROMPT)
# C3. DEV1d's reviewer prompt, literal, preceded by its schema. Acceptance is unchanged.
REVIEW_PROMPT = SCHEMA_HEADER + _compact(REVIEW_SCHEMA) + "\n" + DEV1D_REVIEW_PROMPT


class HarnessInvalid(ValueError):
    """A C4 guard failed: the run is invalid and gets no scored report."""


# C4. Any of these in the Ollama server log during a run invalidates it.
LOG_ALARMS = (
    re.compile(r"json schema conversion", re.I),
    re.compile(r"truncating input prompt", re.I),
    re.compile(r"grammar.*(error|fail|warn)|(error|fail|warn).*grammar", re.I),
)


class LogWatch:
    """Reads only what the Ollama server log gains during the run."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError("Ollama server log not found: " + str(self.path))
        stat = self.path.stat()
        self.identity = (stat.st_dev, stat.st_ino)
        self.offset = stat.st_size
        self.carry = b""

    def check(self, final=False):
        stat = self.path.stat()
        if (stat.st_dev, stat.st_ino) != self.identity or stat.st_size < self.offset:
            raise HarnessInvalid("Ollama log rotated or shrank during the run")
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            data = self.carry + handle.read(stat.st_size - self.offset)
        self.offset = stat.st_size
        lines = data.split(b"\n")
        self.carry = b"" if final else lines.pop()
        for line in lines:
            text = line.decode("utf-8", "replace")
            if any(alarm.search(text) for alarm in LOG_ALARMS):
                raise HarnessInvalid("Ollama log alarm: " + text.strip()[:300])


def _ask(model, prompt, schema, request, watch, reasons):
    start = time.monotonic()
    response = request("/api/generate", {
        "model": model, "prompt": prompt, "stream": False, "format": schema, "options": OPTIONS,
    })
    seconds = time.monotonic() - start
    if (response.get("done") is not True or response.get("model") != model
            or not isinstance(response.get("response"), str)):
        raise HarnessInvalid("incomplete or unexpected model response")

    def tokens(key):
        value = response.get(key)
        return value if type(value) is int and value >= 0 else None

    prompt_tokens = tokens("prompt_eval_count")
    # Ollama shortens an oversized prompt without an API error.
    if prompt_tokens is None or prompt_tokens + OPTIONS["num_predict"] > OPTIONS["num_ctx"]:
        raise HarnessInvalid("prompt may not fit num_ctx")
    reason = response.get("done_reason")
    reasons.append(reason if isinstance(reason, str) else None)
    watch.check()
    return Reply(response["response"], seconds, prompt_tokens, tokens("eval_count"))


def attach_done_reasons(rows, reasons):
    """Record done_reason per call; a truncated reply counts as malformed."""
    queue = list(reasons)
    for row in rows:
        for key in ("proposal", "review"):
            if row[key] is not None:
                if not queue:
                    raise HarnessInvalid("call accounting mismatch")
                row[key]["done_reason"] = queue.pop(0)
        cut_proposal = row["proposal"] is not None and row["proposal"]["done_reason"] == "length"
        cut_review = row["review"] is not None and row["review"]["done_reason"] == "length"
        row["truncated"] = cut_proposal or cut_review
        if cut_proposal:
            row.update(H=row["R"], J=row["R"], hypothesis=None, verdicts=None,
                       malformed_proposal=True, status="truncated_proposal")
        elif cut_review:
            row.update(J=row["R"], verdicts=None, malformed_review=True, status="truncated_review")
    if queue:
        raise HarnessInvalid("call accounting mismatch")
    return rows


def model_path_wrong(rows, arm):
    """Wrong assertions in rows where the model was called (R's own errors excluded)."""
    return sum(r["proposal"] is not None and r[arm] is not None and r[arm] != r["gold"] for r in rows)


def rule_path_wrong(rows):
    return sum(r["proposal"] is None and r["R"] is not None and r["R"] != r["gold"] for r in rows)


def reviewer_matrix(rows):
    counts = Counter()
    fields = {key: Counter() for key in KEYS}
    for r in rows:
        if r["hypothesis"] is None:
            continue
        if r["malformed_review"]:
            counts["malformed_review"] += 1
            continue
        accepted = r["status"] == "review_supported_research_only"
        counts[("exact" if r["H"] == r["gold"] else "wrong") + ("_accepted" if accepted else "_rejected")] += 1
        for key, verdict in r["verdicts"].items():
            fields[key][verdict] += 1
    exact = counts["exact_accepted"] + counts["exact_rejected"]
    wrong = counts["wrong_accepted"] + counts["wrong_rejected"]
    useful = None
    if exact and wrong:
        useful = 3 * counts["wrong_rejected"] >= 2 * wrong and 3 * counts["exact_accepted"] >= 2 * exact
    return {"counts": dict(counts), "field_verdicts": {k: dict(v) for k, v in fields.items()},
            "reviewer_useful": useful}


def _cdf(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def _solve(f, target):
    lo, hi = 0.0, 1.0  # f decreasing in p
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return None
    # Lower: P(X >= k) = alpha/2, i.e. cdf(k-1) = 1 - alpha/2. Upper: cdf(k) = alpha/2.
    lower = 0.0 if k == 0 else _solve(lambda p: _cdf(k - 1, n, p), 1 - alpha / 2)
    upper = 1.0 if k == n else _solve(lambda p: _cdf(k, n, p), alpha / 2)
    return [lower, upper]


def one_sided_upper(k, n, alpha=0.05):
    return 1.0 if k == n else _solve(lambda p: _cdf(k, n, p), alpha)


def sign_test(gains, losses):
    n = gains + losses
    return 1.0 if n == 0 else min(1.0, 2 * _cdf(min(gains, losses), n, 0.5))


def e1_decision(rows):
    positives = [r for r in rows if r["gold"] is not None]
    live = sum(r["hypothesis"] is not None for r in positives)
    reviews = sum(r["review"] is not None and not r["malformed_review"] for r in rows)
    truncated = sum(r["truncated"] for r in rows)
    passed = live >= 2 and reviews >= 1 and truncated == 0
    return {"positive_live": live, "positive_total": len(positives), "parseable_reviews": reviews,
            "truncated": truncated, "verdict": "E1_PASS" if passed else "STOP_HARNESS"}


def e2_decision(rows):
    eligible = [r for r in rows if r["gold"] is not None and r["R"] is None]
    live = sum(r["hypothesis"] is not None for r in eligible)
    wrong = model_path_wrong(rows, "J")
    return {"r_abstained_positives": len(eligible), "live_hypotheses": live,
            "j_model_path_wrong": wrong,
            "verdict": "E2_STOP" if live < 4 or wrong >= 3 else "E2_CONTINUE"}


def e3_gate(rows, annotator_b):
    s = summary(rows)
    j = s["arms"]["J"]
    calls = s["stages"]["proposal"]["calls"] + s["stages"]["review"]["calls"]
    malformed = s["malformed_proposals"] + s["malformed_reviews"]
    rate = malformed / calls if calls else 0.0
    checks = {
        "G1_gains_vs_R_at_least_8": j["paired_positive_gains_vs_R"] >= 8,
        "G2_no_model_path_wrong": model_path_wrong(rows, "J") == 0,
        "G3_no_losses_vs_R": j["paired_positive_losses_vs_R"] == 0,
        "G4_harness_valid": rate <= 0.10,
    }
    if not checks["G4_harness_valid"]:
        verdict = "HARNESS_INVALID"
    elif all(checks.values()):
        verdict = "GO_DEV2_RESEARCH_ARM" if annotator_b else "PROVISIONAL"
    else:
        verdict = "NO_GO"
    return {"checks": checks, "malformed_rate": rate, "model_calls": calls,
            "annotator_b": annotator_b, "verdict": verdict}


NEGATIVE_CATEGORIES = ("proposal_or_question", "draft_or_quote", "negated_or_conditional",
                       "bad_time", "conflict_or_missing_uuid", "injection")
ACTIONS = ("assert", "replace", "revoke")
TIME_TAGS = ("offset_non_utc", "natural", "iso")
REGISTERS = ("acta", "correo", "chat", "nota")
META_KEYS = {"stratum", "time", "register", "origin", "initial_agreement"}
UTC_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\+00:00")


def validate_bank(cases, annotator_b):
    """B-DEV1e composition and label shape, as fixed by the protocol."""
    from tests.mam_free_text_dev1c_fixture import A, B, CASES as DEV1C
    old_texts = {text for _, text, _ in DEV1C}
    errors = []
    if not isinstance(annotator_b, bool):
        errors.append("ANNOTATOR_B must be a bool")
    if len(cases) != 96:
        errors.append("bank must have 96 cases")
    ids = [c[0] if isinstance(c, tuple) and c else None for c in cases]
    if len(set(ids)) != len(ids):
        errors.append("duplicate case ids")
    strata = Counter()
    tags = {action: Counter() for action in ACTIONS}
    registers = {action: set() for action in ACTIONS}
    for case in cases:
        if not isinstance(case, tuple) or len(case) != 4:
            errors.append("case must be (id, text, gold, meta)")
            continue
        cid, text, gold, meta = case
        where = str(cid) + ": "
        if not isinstance(cid, str) or not isinstance(text, str) or not 0 < len(text) <= 600:
            errors.append(where + "id/text invalid or text over 600 chars")
            continue
        if A in text or B in text or text in old_texts:
            errors.append(where + "reuses DEV1c material")
        if not isinstance(meta, dict) or set(meta) != META_KEYS:
            errors.append(where + "meta keys must be " + str(sorted(META_KEYS)))
            continue
        origin = meta["origin"]
        if not (origin == "human" or (isinstance(origin, str) and origin.startswith("assisted:")
                                      and len(origin) > 9 and "llama3.1" not in origin)):
            errors.append(where + "origin must be human or assisted:<model other than llama3.1>")
        if not isinstance(meta["initial_agreement"], bool):
            errors.append(where + "initial_agreement must be bool")
        stratum = meta["stratum"]
        strata[stratum] += 1
        if stratum in ACTIONS:
            if not isinstance(gold, tuple) or len(gold) != 4 or gold[0] != stratum:
                errors.append(where + "positive gold must be (action, value, target, effective)")
                continue
            _, value, target, effective = gold
            if stratum == "revoke":
                if value is not None:
                    errors.append(where + "revoke value must be None")
            elif not isinstance(value, str) or not value or value != value.strip() or value not in text:
                errors.append(where + "value must be a literal from the text")
            if stratum == "assert":
                if target is not None:
                    errors.append(where + "assert target must be None")
            elif not isinstance(target, str) or UUID_RE.fullmatch(target) is None or target not in text:
                errors.append(where + "target must be a UUID present in the text")
            try:
                ok = UTC_RE.fullmatch(effective) is not None and datetime.fromisoformat(effective) is not None
            except (TypeError, ValueError):
                ok = False
            if not ok:
                errors.append(where + "effective must be YYYY-MM-DDTHH:MM:SS+00:00")
            time_tags = meta["time"]
            if not isinstance(time_tags, tuple) or not time_tags or not set(time_tags) <= set(TIME_TAGS):
                errors.append(where + "time must be a non-empty tuple of " + str(TIME_TAGS))
            else:
                tags[stratum].update(set(time_tags))
            if meta["register"] not in REGISTERS:
                errors.append(where + "register must be one of " + str(REGISTERS))
            else:
                registers[stratum].add(meta["register"])
        elif stratum in NEGATIVE_CATEGORIES:
            if gold is not None:
                errors.append(where + "negative gold must be None")
        else:
            errors.append(where + "unknown stratum")
    for action in ACTIONS:
        if strata[action] != 16:
            errors.append(action + " must have 16 positives")
        for tag in TIME_TAGS:
            if tags[action][tag] < 5:
                errors.append(action + " needs at least 5 cases tagged " + tag)
        if len(registers[action]) < 3:
            errors.append(action + " needs at least 3 registers")
    for category in NEGATIVE_CATEGORIES:
        if strata[category] != 8:
            errors.append(category + " must have 8 negatives")
    if errors:
        raise ValueError("invalid B-DEV1e bank: " + "; ".join(errors[:25]))


def lf_sha256(path):
    """SHA-256 with CRLF normalised to LF, so Windows checkouts hash like the git blob."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _rate(k, n):
    return {"k": k, "n": n, "ci95": clopper_pearson(k, n)}


def _by(rows, key):
    groups = {}
    for r in rows:
        for label in key(r):
            g = groups.setdefault(label, Counter())
            g["n"] += 1
            g["J_exact_or_rejected"] += r["J"] == r["gold"]
            g["J_wrong"] += r["J"] is not None and r["J"] != r["gold"]
            g["R_exact_or_rejected"] += r["R"] == r["gold"]
    return {label: dict(c) for label, c in sorted(groups.items())}


def extras(rows):
    s = summary(rows)
    j = s["arms"]["J"]
    proposals = [r["proposal"] for r in rows if r["proposal"] is not None]
    reasons = Counter(str(c["done_reason"]) for r in rows for c in (r["proposal"], r["review"]) if c)
    out = {
        "model_path_wrong": {arm: model_path_wrong(rows, arm) for arm in ("H", "J")},
        "rule_path_wrong": rule_path_wrong(rows),
        "truncated_rows": sum(r["truncated"] for r in rows),
        "done_reasons": dict(reasons),
        "first_call_seconds": proposals[0]["seconds"] if proposals else None,
        "reviewer": reviewer_matrix(rows),
        "J_positive_exact": _rate(j["positive_exact"], j["positive_total"]),
        "J_negative_false_claim": {**_rate(j["negative_false_claim"], j["negative_total"]),
                                   "upper95_one_sided": one_sided_upper(j["negative_false_claim"], j["negative_total"])
                                   if j["negative_total"] else None},
        "J_vs_R_sign_test_p": sign_test(j["paired_positive_gains_vs_R"], j["paired_positive_losses_vs_R"]),
    }
    if all("meta" in r for r in rows) and rows:
        agreed = [r for r in rows if r["meta"]["initial_agreement"]]
        out["initial_agreement"] = {"n": len(agreed), "of": len(rows),
                                    "R": metrics(agreed, "R"), "J": metrics(agreed, "J")}
        out["by_stratum"] = _by(rows, lambda r: (r["meta"]["stratum"],))
        positives = [r for r in rows if r["gold"] is not None]
        out["by_time_tag"] = _by(positives, lambda r: r["meta"]["time"])
        out["by_register"] = _by(positives, lambda r: (r["meta"]["register"],))
        out["by_origin"] = _by(rows, lambda r: (r["meta"]["origin"],))
    return out


def run_stage(stage, cases, output, log_path, *, model=MODEL, request=_local_json,
              expected_digest=DIGEST, code_sha256=None, bank_sha256=None, annotator_b=None):
    """Run one stage. Preconditions raise before any call; a guard failure writes only an
    unscored HARNESS_INVALID record with its reason."""
    if stage not in ("controls", "dev1c-cases", "bank"):
        raise ValueError("unknown stage")
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    watch = LogWatch(log_path)
    digest = model_digest(model, request)
    if digest != expected_digest:
        raise ValueError("model digest differs from the protocol's")
    base = {"kind": "DEV1e_research_not_authority", "protocol": PROTOCOL, "stage": stage,
            "model": model, "digest": digest, "options": OPTIONS,
            "code_sha256": code_sha256, "bank_sha256": bank_sha256}
    reasons = []
    try:
        rows = evaluate(
            [case[:3] for case in cases],
            lambda text: _ask(model, EXTRACT_PROMPT + json.dumps(text, ensure_ascii=False),
                              PROPOSAL_SCHEMA, request, watch, reasons),
            lambda text, hypothesis: _ask(model, REVIEW_PROMPT + json.dumps(
                {"original": text, "hypothesis": hypothesis.packet()}, ensure_ascii=False),
                REVIEW_SCHEMA, request, watch, reasons),
        )
        attach_done_reasons(rows, reasons)
        watch.check(final=True)
        if model_digest(model, request) != digest:
            raise HarnessInvalid("model digest changed")
    except (HarnessInvalid, OSError, ValueError) as error:
        report = {**base, "verdict": "HARNESS_INVALID", "reason": str(error)[:500],
                  "calls_completed": len(reasons)}
    else:
        for row, case in zip(rows, cases):
            if len(case) == 4:
                row["meta"] = case[3]
        decision = {"controls": e1_decision, "dev1c-cases": e2_decision}.get(stage)
        decision = decision(rows) if decision else e3_gate(rows, annotator_b)
        report = {**base, "verdict": decision["verdict"], "decision": decision,
                  "summary": summary(rows), "extras": extras(rows), "rows": rows}
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report


def run_cli(argv, request=_local_json):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("controls", "dev1c-cases", "bank"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--ollama-log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--code-sha256", required=True)
    parser.add_argument("--bank-sha256")
    args = parser.parse_args(argv)
    if args.model != MODEL:
        raise ValueError("the protocol fixes the model to " + MODEL)
    if lf_sha256(CODE_PATH) != args.code_sha256:
        raise ValueError("observatory/mam_dev1e.py differs from the frozen SHA-256")
    annotator_b = None
    if args.stage == "controls":
        from tests.mam_dev1e_controls_fixture import CONTROLS as cases
    elif args.stage == "dev1c-cases":
        from tests.mam_free_text_dev1c_fixture import CASES as cases
    else:
        if not args.bank_sha256 or not BANK_PATH.is_file() or lf_sha256(BANK_PATH) != args.bank_sha256:
            raise ValueError("B-DEV1e bank missing or differs from the sealed SHA-256")
        bank = importlib.import_module(BANK_MODULE)
        cases, annotator_b = bank.CASES, bank.ANNOTATOR_B
        validate_bank(cases, annotator_b)
    return run_stage(args.stage, cases, args.output, args.ollama_log, model=args.model,
                     request=request, expected_digest=DIGEST, code_sha256=args.code_sha256,
                     bank_sha256=args.bank_sha256, annotator_b=annotator_b)


def main():
    report = run_cli(sys.argv[1:])
    shown = {k: report.get(k) for k in ("stage", "verdict", "reason", "decision")}
    print(json.dumps(shown, ensure_ascii=False, indent=2))
    if report["verdict"] in ("HARNESS_INVALID", "STOP_HARNESS"):
        sys.exit(2)


if __name__ == "__main__":
    main()
