"""Rebuild packets without reading any model outputs."""
import json
from pathlib import Path
import sys

from scripts.bemula100_r2c_indexed import build
from scripts.bemula100_r2c_run import dev
from scripts.bemula100_r2e import CASES, RUBRIC, digest
from scripts.bemula100_r2e2 import PACKETS


def generate(root):
    root.mkdir(exist_ok=False)
    for case, (slot, _, _) in CASES.items():
        request, rows, _ = dev(slot, allow_empty=True)
        texts = [row[0] for row in rows]
        _, links, _ = build(texts)
        spans = sorted((int(c.source), c.start, c.end) for group in links.values() for c in group)
        packet = dict(rubric=RUBRIC, request=request, turns=texts, spans=spans)
        if digest(packet) != PACKETS[case]:
            raise ValueError("review packet drift")
        print(case, len(spans), digest(packet))
        (root / (case + ".json")).write_text(json.dumps(packet, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
