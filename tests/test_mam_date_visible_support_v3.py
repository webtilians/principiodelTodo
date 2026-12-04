"""Equal evidence with different currentness, using #254's SQLite path."""
import json

from tests.mam_date_visible_support_fixture import PAIRS
from tests.test_mam_date_revision_lookup_v3 import inspect_case
from tests.test_mam_date_spanish_e2e_v3 import TOKEN_LIMIT


def observed_pair(docs, selected):
    return tuple(sorted((docs[int(key)][0], " ".join(docs[int(key)][1].split()[:TOKEN_LIMIT]))
                        for key in selected))


def without_coverage_claim(answer):
    status, day = answer
    # The latest visible confirmation can be useful; currentness is not certified.
    return ("last_confirmed_unverified", day) if status == "active" else answer


def run():
    rows = []
    for name, old, revision, gold_left, gold_right in PAIRS:
        new = (*old, revision)
        l = inspect_case(old, 14, 14)
        r = inspect_case(new, 14, 14)
        visible_left, visible_right = observed_pair(old, l[1]), observed_pair(new, r[1])
        rows.append({"pair": name, "same_evidence": visible_left == visible_right,
                     "left": l[3][1], "right": r[3][1],
                     "gold": (gold_left, gold_right),
                     "conditioned": (without_coverage_claim(l[3][1]), without_coverage_claim(r[3][1]))})
    return rows


def summary(rows):
    counts = {"opposing_pairs_with_same_evidence": 0, "wrong_definite_removed": 0,
              "correct_definite_withheld": 0}
    for row in rows:
        counts["opposing_pairs_with_same_evidence"] += row["same_evidence"] and row["gold"][0] != row["gold"][1]
        for old, patched, gold in zip((row["left"], row["right"]), row["conditioned"], row["gold"]):
            if old != patched:
                counts["wrong_definite_removed"] += old != gold
                counts["correct_definite_withheld"] += old == gold
    return counts


def test_identical_visible_currentness_contract():
    rows = run()
    assert len(rows) == 4
    for row in rows:
        if row["same_evidence"]:
            assert row["left"] == row["right"]
            assert row["conditioned"][0] == row["conditioned"][1]
        for before, after in zip((row["left"], row["right"]), row["conditioned"]):
            assert before[1] == after[1]
            assert after[0] != "active"
    assert summary(rows)["opposing_pairs_with_same_evidence"] >= 2


if __name__ == "__main__":
    test_identical_visible_currentness_contract()
    rows = run()
    print(json.dumps({"summary": summary(rows), "rows": rows}, ensure_ascii=False))
