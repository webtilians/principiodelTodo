"""Offline AMS retrieval lab using a pinned public multilingual E5 model.

Only public documentation and frozen test paraphrases. No downloads or HTTP
in this program. The mixed arm changes only the candidate pool, not the
queries or emitted record budgets. Caller supplies local ONNX and tokenizer
files; never
substitute hash vectors if the runtime or assets are unavailable.
"""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

from observatory.ams_local_ranking_transfer_dev import PARAPHRASES as TRANSFER
from observatory.ams_pg_paraphrase_ceiling_dev import PARAPHRASES, ceiling
from observatory.ams_pg_revision_transfer_dev import CASES, PACKETS
from observatory.ams_revision_pair_budget_dev import SEEDS, stream
from observatory.ams_revision_flat_five_dev import FRONTS, flat_coverage
from observatory.ams_revision_read_pair_dev import BUDGETS
from src.infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_FILE = "model_qint8_avx512_vnni.onnx"
FILES_SHA256 = {
    MODEL_FILE: "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def verify_assets(directory):
    for name, expected in FILES_SHA256.items():
        with (directory / name).open("rb") as artifact:
            got = hashlib.file_digest(artifact, "sha256").hexdigest()
        if got != expected:
            raise ValueError(f"{name}: not the pinned asset for {MODEL_REVISION}")


class LocalE5:
    def __init__(self, directory):
        verify_assets(directory)
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.role = "passage"
        self.cache = {}
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / MODEL_FILE), sess_options=options,
                                            providers=["CPUExecutionProvider"])

    def precompute(self, role, texts):
        np = self.np
        items = list(dict.fromkeys(t for t in texts if (role, t) not in self.cache))
        for start in range(0, len(items), 16):
            chunk = items[start:start + 16]
            tokens = self.tokenizer.encode_batch([f"{role}: {t}" for t in chunk])
            inputs = {
                "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
            }
            feed = {i.name: inputs[i.name] for i in self.session.get_inputs()}
            hidden = self.session.run(["last_hidden_state"], feed)[0]
            mask = inputs["attention_mask"][:, :, None]
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            assert pooled.shape == (len(chunk), 384) and np.isfinite(pooled).all()
            self.cache.update(((role, t), emb.tolist()) for t, emb in zip(chunk, pooled, strict=True))

    def embed(self, text):
        self.precompute(self.role, (text,))
        return self.cache[self.role, text]


def evaluate(e5, *, mixed=False):
    totals = {}
    fronts = [(domain, rows, cases, TRANSFER[domain]) for domain, rows, cases in FRONTS]
    fronts.append(("postgresql", PACKETS, CASES, PARAPHRASES))
    shared = tuple(r for _, rows, _, _ in fronts for r in rows)
    assert len({r.rid for r in shared}) == len(shared)
    for domain, corpus, cases, paraphrases in fronts:
        pool = shared if mixed else corpus
        payload = {r.rid: r for r in pool}
        forms = tuple((orig, para, expected) for (_, orig, expected), para
                      in zip(cases, paraphrases, strict=True))
        e5.precompute("passage", (r.body for r in pool))
        e5.precompute("query", (q for orig, para, _ in forms for q in (orig, para)))
        for seed in SEEDS:
            for arm, provider in (("hash128", HashEmbeddingProvider(128)),
                                  ("hash384", HashEmbeddingProvider(384)), ("e5", e5)):
                e5.role = "passage"
                db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=provider)
                try:
                    for r in stream(seed, originals=pool):
                        db.add(MemoryRecord(id=r.rid, kind=MemoryKind.EPISODIC, importance=.5,
                                            created_at=datetime(2026, 12, 16), content=r.body,
                                            metadata={"source": r.source}), alone=True)
                    e5.role = "query"
                    for original, para, expected in forms:
                        for form, query in (("original", original), ("paraphrase", para)):
                            ranked = [payload[r.id] for r in db.search(query, top_k=5, record_access=False)]
                            for cap in BUDGETS:
                                ids, used, _ = flat_coverage(query, ranked, cap)
                                n = len(set(ids) & expected)
                                possible = ceiling(ranked, expected, cap)
                                assert len(ranked) == 5 and used <= cap and n <= possible
                                totals.setdefault((domain, form, cap, arm), Counter()).update(
                                    candidate=possible, evidence=n, complete=n == len(expected),
                                    questions=1, total=len(expected))
                finally:
                    db.close()
    return totals


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--mixed", action="store_true", help="single pool for all three domains")
    args = parser.parse_args()
    e5 = LocalE5(args.assets)
    print("model_sha256", FILES_SHA256[MODEL_FILE])
    print(json.dumps({"-".join(map(str, key)): value for key, value in evaluate(e5, mixed=args.mixed).items()},
                     sort_keys=True))
