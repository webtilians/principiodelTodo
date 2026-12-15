"""Coverage diagnostic for the frozen bounded detector, not a semantic leaderboard."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord
from observatory.mam_es_pair_conflicts import Context, Receipt, _parse, detect_pair

ARCHIVE_SHA256 = "4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1"
DEV_MEMBER = "XNLI-1.0/xnli.dev.tsv"
NEG = re.compile(r"no\b", re.IGNORECASE)
SCOPE = ("xnli-dev", "es", "external-lab")
MOMENT = datetime(2026, 1, 1, tzinfo=timezone.utc)


def diagnostic(archive: Path) -> dict:
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("XNLI archive does not match the pinned original")
    by_label: dict[str, Counter] = {}
    with ZipFile(archive) as source, io.TextIOWrapper(source.open(DEV_MEMBER), encoding="utf-8") as dev:
        for record in csv.DictReader(dev, delimiter="\t"):
            if record["language"] != "es":
                continue
            count = by_label.setdefault(record["gold_label"], Counter())
            count["pairs"] += 1
            rows = {rid: record[f"sentence{i}"] for i, rid in enumerate(("a", "b"), 1)}
            count["naive_leading_no_alerts"] += sum(bool(NEG.match(raw)) for raw in rows.values()) == 1
            left, right = (_parse(rid, text) for rid, text in rows.items())
            count["recognized_sentences"] += sum(item is not None for item in (left, right))
            if left is None or right is None or left.field != right.field:
                count["not_eligible"] += 1
                continue
            count["sqlite_pairs"] += 1
            context = Context(SCOPE, "dev-control", left.field, MOMENT, MOMENT + timedelta(days=1), True, True)
            db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
            try:
                proof = {}
                for rid, raw in rows.items():
                    db.add(MemoryRecord(id=rid, kind=MemoryKind.EPISODIC, content=raw, importance=0.5,
                                        created_at=MOMENT), alone=True)
                    proof[rid] = Receipt(SCOPE, rid, sha256(raw.encode("utf-8")).hexdigest(), MOMENT)
                detected = detect_pair(db, SCOPE, ("a", "b"), {"a": context, "b": context},
                                       as_of=MOMENT, known_at=MOMENT, receipts=proof)
                count["bounded_alerts"] += detected is not None
            finally:
                db.close()
    fields = ("pairs", "recognized_sentences", "not_eligible", "sqlite_pairs",
              "bounded_alerts", "naive_leading_no_alerts")
    return {"by_label": {label: {field: count[field] for field in fields} for label, count in by_label.items()},
            "split": "es/validation", "archive_sha256": ARCHIVE_SHA256}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(diagnostic(cli.parse_args().archive), indent=2, sort_keys=True))
