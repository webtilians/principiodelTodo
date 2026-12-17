"""Extract bounded document/revision edges from frozen official BOE XML."""
from datetime import datetime
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

BANK = Path(__file__).with_name("mam_boe_xml_bank_dev.json")
BOE = re.compile(r"BOE-A-[0-9]{4}-[0-9]+")
ARMS = ("signed-date", "visible-original-backlinks", "published-directional")


def _day(s):
    if not s or not re.fullmatch(r"[0-9]{8}", s):
        return None
    try:
        datetime.strptime(s, "%Y%m%d")
    except ValueError:
        return None
    return s


def _one(root, path):
    nodes = root.findall(path)
    return nodes[0].text if len(nodes) == 1 else None


def parse(expected_id, xml):
    if not BOE.fullmatch(expected_id) or len(xml.encode("utf-8")) > 2_000_000 or "<!" in xml:
        return None
    try:
        doc = ET.fromstring(xml)
    except ET.ParseError:
        return None
    if doc.tag != "documento" or len(doc.findall("metadatos")) != 1:
        return None
    if _one(doc, "metadatos/identificador") != expected_id:
        return None
    pub = _day(_one(doc, "metadatos/fecha_publicacion"))
    if not pub:
        return None

    def links(path, label):
        ids = set()
        for row in doc.findall("analisis/referencias/" + path):
            word = row.findall("palabra")
            ident = row.get("referencia", "")
            if (len(word) == 1 and word[0].get("codigo") == "203"
                    and " ".join((word[0].text or "").casefold().split()) == label
                    and BOE.fullmatch(ident) and ident != expected_id):
                ids.add(ident)
        return ids

    return pub, _day(_one(doc, "metadatos/fecha_disposicion")), (
        links("anteriores/anterior", "corrige errores"),
        links("posteriores/posterior", "se corrigen errores"),
    )


def edges(xmls, cutoff, arm):
    assert arm in ARMS and _day(cutoff)
    docs = {key: parsed for key, raw in xmls.items() if (parsed := parse(key, raw))}
    result = set()
    for doc, (pub, signed, (before, after)) in docs.items():
        if arm == "visible-original-backlinks":
            if pub <= cutoff:
                result.update((doc, other) for other in after)
            continue
        for other in before:
            parent = docs.get(other)
            if not parent or parent[0] > pub or (parent[2][1] and doc not in parent[2][1]):
                continue
            if arm == "signed-date":
                eligible = signed and parent[1] and max(parent[1], signed) <= cutoff
            else:
                eligible = pub <= cutoff and parent[0] <= cutoff
            if eligible:
                result.add((other, doc))
    return result


def evaluate():
    bank = json.loads(BANK.read_text())
    docs = {k: v["xml"] for k, v in bank["documents"].items()}
    prefix = "BOE-A-2026-"
    all_pairs = {(prefix + a, prefix + b): day for a, b, day in bank["expected_pairs"]}
    scores = {a: dict(exact=0, n=0, future_edges=0, wrong_edges=0) for a in ARMS}
    for cutoff in bank["cutoffs"]:
        expected = {p for p, pub in all_pairs.items() if pub <= cutoff}
        for order in (docs, dict(reversed(list(docs.items())))):
            for a, s in scores.items():
                answer = edges(order, cutoff, a)
                s["n"] += 1
                s["exact"] += answer == expected
                s["future_edges"] += sum(all_pairs.get(p, "") > cutoff for p in answer)
                s["wrong_edges"] += len(answer - all_pairs.keys())
    return {"arms": scores, "sources": list(docs)}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
