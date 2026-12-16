"""R2-F: a text-only English boundary probe, with no access to gold labels."""
import re

# Preserve offsets and assign the separator to the following unit.
# Avoid blanket splits on commas in lists, dates and numbers.
JOIN = re.compile(
    r",\s+(?=(?:and|but|so|yet|while|whereas|since|because|though|although|"
    r"which|when|then|as|if|unless|plus|or|I|we|you|they|my|our|it|that|this)\b)"
    r"|\s+(?=(?:and|but|yet|then)\s+(?:\w+ly\s+)?"
    r"(?:[a-z]+(?:ed|ing)|need|want|have|has|plan|can|will|must|might|should|"
    r"I|we|you|they|my|our|it|that|this|the\s+\w+\s+(?:is|was|will))\b)"
    r"|\s+(?=(?:because|although|whereas|while|unless)\b)"
    r"|\s+[—–]\s+", re.I)


def split(text, a, b):
    if not 0 <= a < b <= len(text):
        raise ValueError("invalid parent")
    points = [a]
    for match in JOIN.finditer(text, a, b):
        pos = match.start()
        if text[points[-1]:pos].strip() and text[match.end():b].strip():
            points.append(pos)
    return list(zip(points, points[1:] + [b]))


HYPOTHESES = {
    "0054": "I commute from Marrickville to Camperdown for work.",
    "0067": "This describes a specific event in my life that happened or is planned.",
    "0069": "I was recently promoted to senior level.",
}
MODEL = "cross-encoder/nli-deberta-v3-small"


def reader():
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rev = "fa2804872c3b4bd748f38c0185cc85775361e735"
    print("NLI", MODEL, rev, torch.__version__, transformers.__version__, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=rev, use_safetensors=True).eval()
    label, = [int(i) for i, v in model.config.id2label.items() if v.lower() == "entailment"]
    def predict(texts, hypothesis):
        with torch.inference_mode():
            scores = {}
            for start in range(0, len(texts), 16):
                batch = texts[start:start+16]
                inputs = tokenizer(batch, [hypothesis]*len(batch), padding=True, return_tensors="pt")
                values = model(**inputs).logits.softmax(-1)[:, label].tolist()
                scores.update(zip(batch, values, strict=True))
            return scores
    return predict
