"""R2-H blind reader. Inputs contain no labels or prior predictions."""
import json
from pathlib import Path
import sys

MODEL = "google/flan-t5-base"
REV = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
CHOICES = ((True, False), (False, True), (True, True), (False, False))


def prompt(statement, parent, a, b):
    return (f"Context: {parent}\nStatement: {statement}\nFirst: {a}\nSecond: {b}\n"
            "Which excerpts themselves support the statement? Use the context only "
            "to interpret each excerpt. Choose one answer.\n"
            "A: first only\nB: second only\nC: both\nD: neither\nAnswer:")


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


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    result = dict(model=MODEL, revision=REV, rows=infer(rows))
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))
