"""Synthetic-only R2-I. No memory, labels from DEV, or production integrations."""
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import json
from pathlib import Path
import sys

MODEL = "google/flan-t5-base"
REV = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
CHOICES = ((True, False), (False, True), (True, True), (False, False))



LETTERS = "ABCD"
MEANINGS = ["first only", "second only", "both", "neither"]
LUNA = "gpt-5.6-luna"


def mappings():
    for a, b in [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3)]:
        yield [(LETTERS[(i+a) % 4], (i+b) % 4) for i in range(4)]


def suite():
    for first, second, topic, absent in [
        ("I play chess.", "I play tennis.", "I play a game.", "I drive a car."),
        ("I visited Oslo.", "I visited Paris.", "I visited a city.", "I own a dog."),
        ("I own a red car.", "I own a blue boat.", "I own a vehicle.", "I play piano."),
    ]:
        for correct, statement in enumerate((first, second, topic, absent)):
            for reverse in (False, True):
                a, b = (second, first) if reverse else (first, second)
                for mapping in mappings():
                    options = "\n".join(f"{letter}: {MEANINGS[m]}" for letter, m in mapping)
                    prompt = (f"Context: {first} {second}\nStatement: {statement}\nFirst: {a}\nSecond: {b}\n"
                              "Which excerpts themselves support the statement? Use the context only "
                              "to interpret each excerpt. Choose one answer.\n"
                              f"{options}\nAnswer:")
                    yield prompt, mapping, correct, reverse


def flip(m, reverse):
    return 1-m if reverse and m < 2 else m


def score(rows, answers):
    letters, lines, meanings = Counter(), Counter(), Counter()
    choices, success, margins = defaultdict(set), Counter(), []
    for i, ((_, mapping, expected, reverse), answer) in enumerate(zip(rows, answers, strict=True)):
        if isinstance(answer, list):
            if len(answer) != 4 or not all(math.isfinite(x) for x in answer):
                raise ValueError("invalid logits")
            index = next(LETTERS.index(l) for l, m in mapping if flip(m, reverse) == expected)
            margins.append(answer[index] - max(v for j, v in enumerate(answer) if j != index))
            answer = LETTERS[answer.index(max(answer))] if answer.count(max(answer)) == 1 else "?"
        item = i // 14
        if answer not in list(LETTERS):
            choices[item].add(-1)
            letters["invalid"] += 1
            continue
        pos = next(j for j, (l, _) in enumerate(mapping) if l == answer)
        m = mapping[pos][1]
        letters[answer] += 1
        lines[pos+1] += 1
        meanings[MEANINGS[m]] += 1
        chosen = flip(m, reverse)
        choices[item].add(chosen)
        success[item] += int(chosen == expected)
    return dict(correct=sum(success.values()), perfect=sum(n == 14 for n in success.values()),
                stable=sum(len(v) == 1 and -1 not in v for v in choices.values()),
                letters=dict(letters), lines=dict(lines), meanings=dict(meanings),
                margin=sum(margins)/len(margins) if margins else None,
                passed=len(rows) == 168 and sum(success.values()) == 168)


def infer(rows):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, revision=REV, use_safetensors=True).eval()
    tokens = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != 4:
        raise ValueError("answer vocabulary")
    texts = sorted({q for _, forward, reverse in rows for q in (forward, reverse)},
                   key=lambda s: (len(s), s))
    logits = {}
    with torch.inference_mode():
        for start in range(0, len(texts), 12):
            batch = texts[start:start+12]
            data = tok(batch, padding=True, return_tensors="pt")
            if data.input_ids.shape[1] > 512:
                raise ValueError("would truncate")
            initial = torch.full((len(batch), 1), model.config.decoder_start_token_id)
            scores = model(**data, decoder_input_ids=initial).logits[:, 0, [t[0] for t in tokens]]
            logits.update(zip(batch, scores.tolist(), strict=True))
    return [[key, logits[f], logits[r]] for key, f, r in rows]



def luna(prompts):
    from openai import OpenAI
    client = OpenAI(max_retries=0, timeout=60)

    def call(prompt):
        result = client.chat.completions.create(
            model=LUNA, messages=[{"role": "user", "content": prompt}],
            temperature=0, reasoning_effort="none", max_completion_tokens=8)
        choice = result.choices[0]
        return (choice.message.content or "").strip() if choice.finish_reason == "stop" else "?"

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(call, prompts))


def main(mode):
    rows = list(suite())
    prompts = [row[0] for row in rows]
    fingerprint = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    print("R2I manifest", fingerprint, len(set(prompts)), flush=True)
    if mode == "freeze":
        return
    if mode == "flan":
        results = infer([(i, prompts[i], prompts[i+1]) for i in range(0, len(rows), 2)])
        answers = [a for _, f, r in results for a in (f, r)]
    elif mode == "luna":
        answers = luna(prompts)
    else:
        raise ValueError(mode)
    print("R2I", mode, score(rows, answers))
    Path(mode + ".json").write_text(json.dumps([fingerprint, answers], allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
