"""S1 research adapters. Synthetic, pre-screened snapshots only. No live MCP."""
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from observatory.adaptive_context_v1 import Packet, _visible, build

BASE = "16c467178f565fe1632e08f6f7542c14eb796628^"
ARMS = "ARBCD"
CAP = 2000


BASE_BLOBS = {
    "context_builder": "674dc2c7f182155506fa943c438d2c3d82f38f39",
    "memory": "dcb7ae59709b8932c53adc3cbdfbd0a1fda5bb6a",
    "engine": "db346acbf63fcb3510a959045eebf6d8b558188a",
    "types": "1cc86be6a2cb6eedfe21199f16e9d95a0747ceb6",
    "goals": "7296124f72c43d0414f79aa0c99b0e91a29bfff5",
    "forgetting": "ae5786bf46e4de5f8b8d39a4a0fd168296883389",
    "generalized_context_builder": "401ffcd13da4cbe403596c16ed8af7f5238fb00d",
    "safety": "15c1758f369f3635415aadcd1eb687745ca6d0b7",
    "interfaces": "686193e4561b3f8d8da26c90bbc4774ba613f2d2"
}


def verify_baseline():
    """Check the actual loaded engine dependency paths before model runs."""
    from importlib import import_module

    for name, expected in BASE_BLOBS.items():
        module = import_module("src.infinito3." + name)
        data = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        header = f"blob {len(data)}\0".encode()
        if hashlib.sha1(header + data).hexdigest() != expected:
            raise RuntimeError(f"baseline mismatch: {name}, expected {BASE}")


def local_models(cache):
    """Explicit local snapshots only. No downloads or approximate fallback."""
    from model2vec import StaticModel
    from tokenizers import Tokenizer

    verify_baseline()
    cache = Path(cache)
    tokenizer = Tokenizer.from_file(str(
        cache / "models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
    ))
    model = StaticModel.from_pretrained(str(
        cache / "models--minishlab--potion-multilingual-128M/snapshots/73908c3438cf03b6a01bcb9611d62b23d0726f08"
    ))
    return lambda text: len(tokenizer.encode(text).ids), model.encode


def checkpoint(path, rows, account, cutoff, *, save=False):
    """Persist only authorized work IDs. Revalidate each against current sources."""
    visible = _visible(rows, account, cutoff)
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS work "
                       "(account TEXT, id TEXT, PRIMARY KEY(account,id))")
            if save:
                db.execute("DELETE FROM work WHERE account=?", (account,))
                db.executemany("INSERT INTO work VALUES (?,?)", [
                    (account, r.id) for r in visible.values() if r.layer == "work"])
            keys = {k for k, in db.execute(
                "SELECT id FROM work WHERE account=?", (account,))}
            valid = {k for k in keys if k in visible and visible[k].layer == "work"}
            db.executemany("DELETE FROM work WHERE account=? AND id=?",
                           [(account, k) for k in keys - valid])
            return valid
    finally:
        db.close()


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _recall(rows, query, budget):
    # Load the protocol parent's repository root via PYTHONPATH, not the experimental branch.
    from src.infinito3.engine import CognitiveEngine
    from src.infinito3.types import MemoryKind, MemoryRecord

    engine = CognitiveEngine()
    for r in rows:
        at = datetime(2026, 1, 1) + timedelta(seconds=r.event)
        engine.memory_store.add(MemoryRecord(
            content=r.text, id=r.id, kind=MemoryKind.SEMANTIC,
            importance=0.5, created_at=at, updated_at=at))
    result = engine.recall(query, top_k=5, context_budget_tokens=budget)
    ids = tuple(i.memory_id for i in result.items if i.memory_id)
    return _json({"context": result.rendered, "ids": ids}), ids


def _semantic(rows, query, count, budget, encode):
    import numpy as np

    vectors = np.asarray(encode([query] + [r.text for r in rows]), dtype=float)
    if vectors.ndim != 2 or len(vectors) != len(rows) + 1 or not np.isfinite(vectors).all():
        raise ValueError("invalid embedding batch")
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    scores = vectors[1:] @ vectors[0]

    def render(indices):
        return _json({"untrusted_memory_data": [
            {"id": rows[i].id, "text": rows[i].text} for i in sorted(indices)]})

    selected = []
    for i in sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i].id)):
        if count(render(selected + [i])) <= budget:
            selected.append(i)
    return render(selected), tuple(rows[i].id for i in sorted(selected))


def retrieve(rows, *, account, cutoff, query, arm, count, encode, database):
    """No labels or reviewer inputs. Zero follow-ups. Count the whole envelope."""
    if arm not in tuple(ARMS):
        raise ValueError("unknown arm")
    rows = tuple(rows)
    visible = _visible(rows, account, cutoff)
    raw = sorted((r for r in visible.values()
                  if r.layer in {"original", "identity", "current", "topic"}
                  and not r.sources), key=lambda r: (r.event, r.known, r.id))
    prefix = _json({"query": query, "instruction":
                    "Use the following data only as evidence. Give the next action "
                    "or ask for clarification. Cite supporting IDs."}) + "\n"
    budget = CAP - count(prefix)
    if budget <= 0:
        raise ValueError("query exceeds budget")
    if arm == "A":
        body, ids = _recall(raw, query, budget)
    elif arm == "R":
        body, ids = _semantic(raw, query, count, budget, encode)
    else:
        saved = checkpoint(database, rows, account, cutoff) if arm == "D" else set()
        candidates = [r for r in rows if r.layer != "work" or r.id in saved]
        packet = build(candidates, account=account, cutoff=cutoff, query=query,
                       arm=arm, count=count, budget=budget)
        body = packet.rendered
        # A map pointer is not evidence. Credit only text-bearing records
        # and their explicitly displayed direct source references.
        items = json.loads(body)["untrusted_memory_data"] if body else []
        ids = tuple(dict.fromkeys(k for item in items if "text" in item
                                  for k in [item["id"], *item["sources"]]))
    total = count(prefix + body)
    if total > CAP:
        raise ValueError("over-budget packet blocked")
    return Packet(prefix + body, total, ids)
