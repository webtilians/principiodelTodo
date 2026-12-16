"""Paired CPU inference on frozen DEV text only. No planner, links or labels."""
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


def main(root, out):
    import torch
    import transformers
    from huggingface_hub import model_info
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rev = model_info(MODEL).sha
    print("NLI", MODEL, rev, torch.__version__, transformers.__version__, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=rev, use_safetensors=True).eval()
    label, = [int(i) for i, v in model.config.id2label.items() if v.lower() == "entailment"]
    result = dict(model=MODEL, revision=rev, hypotheses=HYPOTHESES, cases={})
    with torch.inference_mode():
        for case, hypothesis in HYPOTHESES.items():
            packet = json.loads((root / (case + ".json")).read_text(encoding="utf-8"))
            texts = sorted({t for f in (False, True) for *_, t in units(packet, f)})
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
