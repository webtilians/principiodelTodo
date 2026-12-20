"""Replay predicted edges in private temporary stores, never reading an account."""
from contextlib import closing
import json
import random
import sys
import tempfile
from pathlib import Path

from observatory import muse_associations as screen
from src.infinito3.mcp_server import AgentMemory, LINKED_HEADER


def replay(lines):
    manifest, *rows, summary = [json.loads(line) for line in lines if line.strip()]
    if summary["failures"] or [r["seed"] for r in rows] != list(screen.SEEDS):
        raise ValueError("Incomplete run")
    for row in rows:
        seed = row["seed"]
        _, gold = screen.panel(seed)
        scores = screen.score(row["raw"], gold)
        if any(row[k] != v for k, v in scores.items()):
            raise ValueError("Score mismatch")
        pairs = screen.CASES.copy()
        random.Random(seed).shuffle(pairs)
        with tempfile.TemporaryDirectory() as folder, closing(AgentMemory(str(Path(folder) / "screen.db"))) as mem:
            for a, b, _ in pairs:
                mem.remember(a, kind="fact")
                mem.remember(b, kind="decision")
            ids = {m.content: m.id for m in mem.store.all()}
            predictions = json.loads(row["raw"])["links"]
            links = [{"ids": [ids[pairs[i-1][0]], ids[pairs[i-1][1]]],
                      "statement": "Enlace experimental."} for i in predictions]
            result = dict(seed=seed, selected=0, joined=0, wrong=0, scope_leaks=0, forgotten_leaks=0)
            for i, (a, b, truth) in enumerate(pairs, 1):
                base = mem.recall(a, limit=1)
                linked = mem.recall(a, limit=1, links=links)
                if not linked.startswith(base):
                    raise ValueError("Primary selection changed")
                if ids[a] not in base:
                    continue
                result["selected"] += 1
                joined = linked.partition(LINKED_HEADER)[2]
                if ids[b] in joined:
                    result["joined" if truth else "wrong"] += 1
                if LINKED_HEADER in mem.recall(a, limit=1, kind="fact", links=links):
                    result["scope_leaks"] += 1
            targets = [edge["ids"][1] for edge in links]
            if targets:
                mem.forget(targets)
            for a, _, _ in pairs:
                response = mem.recall(a, limit=1, links=links)
                if any(target in response for target in targets):
                    result["forgotten_leaks"] += 1
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    replay(Path(sys.argv[1]).read_text(encoding="utf-8-sig").splitlines())
