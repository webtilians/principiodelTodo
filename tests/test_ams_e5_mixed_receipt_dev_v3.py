import json
from pathlib import Path

from observatory.ams_pg_revision_transfer_dev import PACKETS
from observatory.ams_revision_flat_five_dev import FRONTS


def test_mixed_receipt_compares_same_questions_and_budget():
    root = Path(__file__).resolve().parents[1] / "observatory"
    scoped = json.loads((root / "ams_e5_local_result_dev.json").read_text())
    mixed = json.loads((root / "ams_e5_mixed_result_dev.json").read_text())
    assert scoped.keys() == mixed.keys()
    for key in mixed:
        assert scoped[key]["questions"] == mixed[key]["questions"]
        assert scoped[key]["total"] == mixed[key]["total"]
        assert mixed[key]["evidence"] <= mixed[key]["candidate"] <= mixed[key]["total"]
    keys = [k for k in mixed if k.endswith("paraphrase-525-e5")]
    assert sum(scoped[k]["evidence"] for k in keys) == 264
    assert sum(mixed[k]["evidence"] for k in keys) == 224
    assert len({r.rid for r in (*PACKETS, *(r for _, rows, _ in FRONTS for r in rows))}) == 32
