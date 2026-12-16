"""Bracket focus probe. Brackets do not guarantee attention to the target."""
import json
from pathlib import Path
import sys
from scripts.bemula100_r2f_split import units

# Human normalization of the three requests, not a general intent parser.
HYPOTHESES = {
    "0054": "I commute from Marrickville to Camperdown for work.",
    "0067": "This describes a specific event in my life that happened or is planned.",
    "0069": "I was recently promoted to senior level.",
}
MODEL = "cross-encoder/nli-deberta-v3-small"


MODES = ("isolated", "marked", "context", "unmarked")


def premises(packet, mode):
    parents = units(packet, False)
    for k, i, a, b, t in units(packet, True):
        _, _, x, y, parent = parents[k]
        if mode == "isolated" or (x, y) == (a, b):
            value = t
        elif mode == "unmarked":
            value = parent
        else:
            focus = "[" + t + "]"
            value = focus if mode == "marked" else parent[:a-x] + focus + parent[b-x:]
        yield k, i, a, b, value


def main(root, out):
    import torch
    import transformers

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rev = "fa2804872c3b4bd748f38c0185cc85775361e735"
    print("NLI", MODEL, rev, torch.__version__, transformers.__version__, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=rev, use_safetensors=True).eval()
    label, = [int(i) for i, v in model.config.id2label.items() if v.lower() == "entailment"]
    result = dict(model=MODEL, revision=rev, hypotheses=HYPOTHESES, cases={})
    with torch.inference_mode():
        for case, hypothesis in HYPOTHESES.items():
            packet = json.loads((root / (case + ".json")).read_text(encoding="utf-8"))
            texts = sorted({p[-1] for mode in MODES for p in premises(packet, mode)})
            scores = {}
            for start in range(0, len(texts), 16):
                batch = texts[start:start+16]
                inputs = tokenizer(batch, [hypothesis]*len(batch), padding=True, return_tensors="pt")
                values = model(**inputs).logits.softmax(-1)[:, label].tolist()
                scores.update(zip(batch, values, strict=True))
            result["cases"][case] = scores
            print("scored", case, len(scores), flush=True)
    out.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
