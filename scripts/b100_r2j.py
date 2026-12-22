"""Synthetic-only R2-J. No memory, labels from DEV, or production integrations.

Protocol: docs/B100_R2J_PROTOCOL.md. Part A is the 168 R2-I prompts with only the
response instruction changed; part B is 336 new synthetic prompts (24 items).
"""
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.b100_r2i import LETTERS, LUNA, MEANINGS, flip, mappings
from scripts.b100_r2i import suite as suite_r2i

MANIFEST = Path(__file__).resolve().parent.parent / "research" / "b100" / "r2j" / "manifest.json"
INSTRUCTION = ("Choose one answer. Reply with a JSON object with keys letter and text: "
               "the chosen letter and the full text of that option, copied exactly as printed.")
SCHEMA = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": {
    "type": "object",
    "properties": {"letter": {"type": "string", "enum": list(LETTERS)},
                   "text": {"type": "string", "enum": list(MEANINGS)}},
    "required": ["letter", "text"], "additionalProperties": False}}}
PARAMS = {"model": LUNA, "temperature": 0, "reasoning_effort": "none",
          "max_completion_tokens": 48, "timeout": 60, "max_retries": 0}
MAPS = list(mappings())
PER_ITEM = 14

# Part B topic sets. Invented for this test; no DEV, Lite, Bemula or user data.
# Expected meaning k is the statement (first, second, topic, absent)[k].
TOPICS_B = [
    # two short sentences
    dict(context="I grow basil. I grow mint.", first="I grow basil.", second="I grow mint.",
         topic="I grow herbs.", absent="I grow roses."),
    dict(context="My sister plays violin. My brother plays piano.",
         first="My sister plays violin.", second="My brother plays piano.",
         topic="A member of my family plays an instrument.", absent="My mother plays golf."),
    # one sentence split into two clauses of different facts
    dict(context="I adopted a dog last year and I adopted a cat in spring.",
         first="I adopted a dog last year.", second="I adopted a cat in spring.",
         topic="I adopted an animal.", absent="I sold a house."),
    dict(context="I painted the kitchen on Monday and I painted the garage on Tuesday.",
         first="I painted the kitchen on Monday.", second="I painted the garage on Tuesday.",
         topic="I painted part of my home.", absent="I repaired the roof."),
    # siblings and the absent statement share content words
    dict(context="I parked the truck in Seville. I parked the van in Madrid.",
         first="I parked the truck in Seville.", second="I parked the van in Madrid.",
         topic="I parked a vehicle in a city.", absent="I parked the bus in Lisbon."),
    dict(context="I read a book about Rome. I read a book about Athens.",
         first="I read a book about Rome.", second="I read a book about Athens.",
         topic="I read a book about a city.", absent="I read a magazine about Rome."),
]


def suite_a():
    for prompt, mapping, correct, reverse in suite_r2i():
        if prompt.count("Choose one answer.") != 1 or not prompt.endswith("\nAnswer:"):
            raise ValueError("unexpected R2-I prompt")
        yield (prompt.replace("Choose one answer.", INSTRUCTION)[:-len("\nAnswer:")],
               mapping, correct, reverse)


def suite_b():
    for t in TOPICS_B:
        for correct, statement in enumerate((t["first"], t["second"], t["topic"], t["absent"])):
            for reverse in (False, True):
                a, b = (t["second"], t["first"]) if reverse else (t["first"], t["second"])
                for mapping in mappings():
                    options = "\n".join(f"{letter}: {MEANINGS[m]}" for letter, m in mapping)
                    yield (f"Context: {t['context']}\nStatement: {statement}\nFirst: {a}\n"
                           f"Second: {b}\nWhich excerpts themselves support the statement? "
                           f"Use the context only to interpret each excerpt. {INSTRUCTION}\n{options}",
                           mapping, correct, reverse)


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def manifest():
    a, b = list(suite_a()), list(suite_b())
    return {"part_a": {"calls": len(a), "unique_prompts": len({r[0] for r in a}), "sha256": digest(a)},
            "part_b": {"calls": len(b), "unique_prompts": len({r[0] for r in b}), "sha256": digest(b)},
            "all": {"calls": len(a) + len(b), "sha256": digest(a + b)},
            "instruction_sha256": hashlib.sha256(INSTRUCTION.encode()).hexdigest(),
            "schema_sha256": digest(SCHEMA), "params": PARAMS}


def decode(response, mapping):
    """Return (status, chosen meaning index or None). Status: ok, invalid, inconsistent."""
    if (not isinstance(response, dict) or response.get("finish") != "stop"
            or response.get("refusal") or not isinstance(response.get("content"), str)):
        return "invalid", None
    try:
        data = json.loads(response["content"])
    except ValueError:
        return "invalid", None
    if not isinstance(data, dict) or set(data) != {"letter", "text"}:
        return "invalid", None
    letter, text = data["letter"], data["text"]
    printed = {l: MEANINGS[m] for l, m in mapping}
    if letter not in printed or text not in MEANINGS:
        return "invalid", None
    if printed[letter] != text:
        return "inconsistent", None
    return "ok", next(m for l, m in mapping if l == letter)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def score_part(rows, responses):
    if len(rows) != len(responses) or len(rows) % PER_ITEM:
        raise ValueError("incomplete run")
    status, letters, lines, meanings = Counter(), Counter(), Counter(), Counter()
    confusion, axis = Counter(), Counter()
    chosen_by_item, correct_by_item = {}, Counter()
    for i, ((_, mapping, expected, reverse), response) in enumerate(zip(rows, responses, strict=True)):
        state, m = decode(response, mapping)
        status[state] += 1
        item = i // PER_ITEM
        if state != "ok":
            chosen_by_item.setdefault(item, set()).add(-1)
            continue
        letter = next(l for l, v in mapping if v == m)
        letters[letter] += 1
        lines[[l for l, _ in mapping].index(letter) + 1] += 1
        meanings[MEANINGS[m]] += 1
        chosen = flip(m, reverse)
        confusion[f"{MEANINGS[expected]} -> {MEANINGS[chosen]}"] += 1
        chosen_by_item.setdefault(item, set()).add(chosen)
        if chosen == expected:
            correct_by_item[item] += 1
        else:
            axis["baseline" if MAPS.index(mapping) == 0 else
                 "letter rotation" if MAPS.index(mapping) < 4 else "meaning rotation"] += 1
    items = len(rows) // PER_ITEM
    correct = sum(correct_by_item.values())
    return dict(calls=len(rows), valid=status["ok"], inconsistent=status["inconsistent"],
                invalid=status["invalid"], correct=correct, wilson95=wilson(correct, len(rows)),
                items=items, perfect=sum(correct_by_item[i] == PER_ITEM for i in range(items)),
                stable=sum(len(v) == 1 and -1 not in v for v in chosen_by_item.values()),
                letters=dict(letters), lines=dict(lines), meanings=dict(meanings),
                confusion=dict(confusion), errors_by_axis=dict(axis))


def score(responses):
    a, b = list(suite_a()), list(suite_b())
    if len(responses) != len(a) + len(b):
        raise ValueError("missing calls")
    pa, pb = score_part(a, responses[:len(a)]), score_part(b, responses[len(a):])
    g1 = pa["valid"] + pb["valid"] == len(a) + len(b) and pa["inconsistent"] + pb["inconsistent"] == 0
    g2 = pa["correct"] == 168 and pa["perfect"] == 12
    g3 = pb["correct"] == 336 and pb["perfect"] == 24
    return dict(part_a=pa, part_b=pb, G1=g1, G2=g2, G3=g3, passed=g1 and g2 and g3)


def luna(prompts):
    from openai import OpenAI
    client = OpenAI(max_retries=PARAMS["max_retries"], timeout=PARAMS["timeout"])

    def call(prompt):
        try:
            result = client.chat.completions.create(
                model=LUNA, messages=[{"role": "user", "content": prompt}],
                temperature=PARAMS["temperature"], reasoning_effort=PARAMS["reasoning_effort"],
                max_completion_tokens=PARAMS["max_completion_tokens"], response_format=SCHEMA)
            choice, usage = result.choices[0], result.usage
            return {"finish": choice.finish_reason, "content": choice.message.content,
                    "refusal": getattr(choice.message, "refusal", None),
                    "tokens": [usage.prompt_tokens, usage.completion_tokens] if usage else None}
        except Exception as error:  # an API failure is an invalid call, never retried
            return {"error": type(error).__name__}

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(call, prompts))


def main(mode, path=None):
    current = manifest()
    if mode == "manifest":
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        print("R2J manifest written", current["all"]["sha256"])
        return
    if json.loads(MANIFEST.read_text()) != current:
        raise SystemExit("R2J manifest mismatch: suite, schema or parameters changed")
    print("R2J manifest", current["all"]["sha256"], current["all"]["calls"], flush=True)
    if mode == "freeze":
        return
    if mode == "luna":
        rows = list(suite_a()) + list(suite_b())
        responses = luna([r[0] for r in rows])
        Path("luna.json").write_text(json.dumps([current["all"]["sha256"], responses], allow_nan=False))
        tokens = [r["tokens"] for r in responses if r.get("tokens")]
        print("R2J tokens in/out", sum(t[0] for t in tokens), sum(t[1] for t in tokens))
    elif mode == "score":
        fingerprint, responses = json.loads(Path(path).read_text())
        if fingerprint != current["all"]["sha256"]:
            raise SystemExit("R2J run does not match the frozen manifest")
    else:
        raise ValueError(mode)
    print("R2J", json.dumps(score(responses), sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
