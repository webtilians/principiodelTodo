"""Instruction probe on unlabelled packets. No planner or production IO."""
import json
from pathlib import Path
import re
import sys

from scripts.bemula100_r2f_nli import HYPOTHESES
from scripts.bemula100_r2f_split import units

MODEL = "google/flan-t5-small"


def evidence(target, quote, start):
    q = quote.strip()
    i = target.find(q)
    if i < 0 or not re.search(r"\w", q) or target.find(q, i + 1) >= 0:
        return None
    return [start + i, start + i + len(q)]


def question(request, target, context=""):
    prefix = f"Context: {context}\n" if context else ""
    return (prefix + f"Target: {target}\nStatement: {request}\n"
            "Does the target itself support the statement? Use context only to "
            "interpret the target. Ignore evidence outside the target. Answer yes or no.")


def prompts(packet, request):
    parents = units(packet, False)
    for k, i, a, b, t in units(packet, True):
        _, _, x, y, parent = parents[k]
        yield (k, i, a, b), t, (question(request, parent), question(request, t),
                               question(request, t, parent if (a, b) != (x, y) else ""))


def main(root, out, model_id=MODEL):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from huggingface_hub import model_info
    rev = model_info(model_id).sha
    print(model_id, rev, flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id, revision=rev, use_safetensors=True).eval()
    yes, no = [tok.encode(w, add_special_tokens=False) for w in ("yes", "no")]
    if len(yes) != 1 or len(no) != 1 or yes == no:
        raise ValueError("unexpected label tokens")

    @torch.inference_mode()
    def infer(inputs, quote=False):
        result = {}
        texts = sorted(set(inputs), key=lambda s: (len(s), s))
        for pos in range(0, len(texts), 16):
            batch = texts[pos:pos+16]
            data = tok(batch, padding=True, return_tensors="pt")
            if data.input_ids.shape[1] > 512:
                raise ValueError("would exceed context")
            if quote:
                output = model.generate(**data, max_new_tokens=32, do_sample=False)
                values = tok.batch_decode(output, skip_special_tokens=True)
            else:
                start = torch.full((len(batch), 1), model.config.decoder_start_token_id)
                logits = model(**data, decoder_input_ids=start).logits[:, 0]
                values = (logits[:, yes[0]] - logits[:, no[0]]).tolist()
            result.update(zip(batch, values, strict=True))
        return result

    probes = []
    for fact, other in [("I own a red car.", "I own a blue boat."),
                        ("I visited Oslo.", "I visited Paris."),
                        ("I play chess.", "I play tennis.")]:
        for request in (fact, other):
            for target in (fact, other):
                probes.append((request == target, question(request, target, fact + " " + other)))
    checks = infer(q for _, q in probes)
    sanity = [(expected, checks[q]) for expected, q in probes]
    print("synthetic true/false positives", *[
        sum(m > 0 for e, m in sanity if e == flag) for flag in (True, False)], flush=True)
    report = dict(model=model_id, revision=rev, sanity=sanity, cases={})
    if out is None:
        return
    for case, request in HYPOTHESES.items():
        packet = json.loads((root / (case + ".json")).read_text(encoding="utf-8"))
        rows = list(prompts(packet, request))
        margins = infer(q for _, _, qs in rows for q in qs)
        asks = {key: f"Target: {t}\nStatement: {request}\nCopy the exact words "
                "from the target that support the statement."
                for key, t, qs in rows if margins[qs[2]] > 0}
        quotes = infer(asks.values(), quote=True)
        report["cases"][case] = [
            [key, [margins[q] for q in qs], quotes[asks[key]] if key in asks else ""]
            for key, _, qs in rows]
        print(case, len(rows), "quote requests", len(asks), flush=True)
    out.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    if "--check-base" in sys.argv:
        main(Path(sys.argv[1]), None)
        main(Path(sys.argv[1]), Path(sys.argv[2]), "google/flan-t5-base")
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
