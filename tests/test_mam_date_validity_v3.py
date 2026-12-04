"""MAM DEV: compare validity readers on identical, annotated evidence."""
import json
from dataclasses import dataclass
from datetime import date

def D(n):
    return date(2026, 6, n)
SCOPE = ("prisma", "demo")
INSUFFICIENT = ("insufficient", None)
REVOKED = ("revoked", None)
CONFLICT = ("conflict", None)


@dataclass(frozen=True)
class Evidence:
    key: str
    text: str
    action: str
    received: date
    effective: date
    scheduled: date | None = None
    target: str | None = None
    scope: tuple[str, str] = SCOPE


def known(records, cutoff):
    return [row for row in records if row.scope == SCOPE and row.received <= cutoff]


def control(records, as_of, cutoff):
    candidates = [row for row in known(records, cutoff) if row.action == "confirm"]
    if not candidates:
        return INSUFFICIENT
    winner = max(candidates, key=lambda row: (row.received, row.key))
    return "active", winner.scheduled


def resolve(records, as_of, cutoff):
    applicable = [row for row in known(records, cutoff) if row.effective <= as_of]
    confirmed = {row.key: row for row in applicable if row.action == "confirm"}
    superseded = {row.target for row in confirmed.values() if row.target in confirmed
                  and row.target != row.key and confirmed[row.target].effective <= row.effective}
    revoked = {row.target for row in applicable if row.action == "revoke" and row.target in confirmed
               and confirmed[row.target].effective <= row.effective}
    dates = {row.scheduled for key, row in confirmed.items() if key not in superseded | revoked}
    if len(dates) > 1:
        return CONFLICT
    if dates:
        return "active", next(iter(dates))
    return REVOKED if revoked else INSUFFICIENT


def answer(reader, records, as_of, cutoff):
    # Keep the original citations available for audit independently of validity.
    return reader(records, as_of, cutoff), tuple((row.key, row.text) for row in records)


def confirm(key, day, *, receipt=6, effect=6, target=None, scope=SCOPE):
    return Evidence(key, f"Queda confirmada la fecha del día {day}.", "confirm",
                    D(receipt), D(effect), D(day), target, scope)


def revoke(key, target, *, receipt=8, effect=10, scope=SCOPE):
    return Evidence(key, f"La anulación de {target} surte efecto el día {effect}.",
                    "revoke", D(receipt), D(effect), target=target, scope=scope)


@dataclass(frozen=True)
class Case:
    name: str
    docs: tuple[Evidence, Evidence]
    as_of: int
    cutoff: int
    expected: tuple[str, date | None]
    blind_spot: bool = False


OLD = confirm("A", 20)
NOTICE = Evidence("N", "La circular no anuncia novedades.", "notice", D(9), D(9))
PENDING = Evidence("P", "Se propone el día 24, pendiente de aprobación.", "propose", D(7), D(7), D(24))
NEW = confirm("B", 24, receipt=8, effect=10, target="A")
ON_20 = ("active", D(20))
ON_24 = ("active", D(24))
CASES = (
    Case("persistent", (OLD, NOTICE), 12, 12, ON_20),
    Case("proposal_does_not_replace", (OLD, PENDING), 12, 12, ON_20),
    Case("before_revocation", (OLD, revoke("R", "A")), 9, 9, ON_20),
    Case("effective_day", (OLD, revoke("R", "A")), 10, 10, REVOKED),
    Case("after_revocation", (OLD, revoke("R", "A")), 12, 12, REVOKED),
    Case("late_notice_at_original_cutoff", (OLD, revoke("R", "A", receipt=14)), 12, 12, ON_20),
    Case("late_notice_reconstructing_history", (OLD, revoke("R", "A", receipt=14)), 12, 14, REVOKED),
    Case("future_confirmation", (OLD, NEW), 9, 9, ON_20),
    Case("replacement_on_effective_day", (OLD, NEW), 10, 10, ON_24),
    Case("replacement_arrives_late", (OLD, confirm("B", 24, receipt=13, effect=10, target="A")), 12, 12, ON_20),
    Case("wrong_project", (OLD, revoke("R", "A", scope=("atlas", "demo"))), 12, 12, ON_20),
    Case("wrong_event", (OLD, revoke("R", "A", scope=("prisma", "visita"))), 12, 12, ON_20),
    Case("revokes_proposal_not_confirmation", (OLD, revoke("R", "P")), 12, 12, ON_20),
    Case("revocation_precedes_confirmation", (OLD, revoke("R", "A", receipt=4, effect=5)), 12, 12, ON_20),
    Case("unlinked_conflict", (OLD, confirm("X", 25, receipt=9, effect=9)), 12, 12, CONFLICT),
    Case("proposal_only", (PENDING, NOTICE), 12, 12, INSUFFICIENT),
    Case("target_not_visible", (revoke("R", "A"), PENDING), 12, 12, INSUFFICIENT),
    Case("no_revival", (NEW, revoke("R", "B", receipt=11, effect=12)), 12, 12, REVOKED),
    Case("replacement_not_visible", (OLD, NOTICE), 13, 13, ON_24, True),
)


def report():
    rows = []
    for case in CASES:
        results = []
        docs = case.docs
        assert len({row.key for row in docs}) == 2
        for reader in (control, resolve):
            first, citations = answer(reader, docs, D(case.as_of), D(case.cutoff))
            inverse, backwards = answer(reader, docs[::-1], D(case.as_of), D(case.cutoff))
            assert citations == tuple((row.key, row.text) for row in docs)
            assert first == inverse and citations == backwards[::-1]
            results.append(first)
        rows.append((case, *results))
    return rows


def test_mam_temporal_reader_contract():
    rows = report()
    for case, baseline, actual in rows:
        if case.blind_spot:
            # Missing replacement: honest known-evidence answer still differs from world state.
            assert baseline == actual == ON_20 and actual != case.expected
        else:
            assert actual == case.expected
    assert sum(actual == case.expected for case, _, actual in rows) > sum(
        baseline == case.expected for case, baseline, _ in rows
    )


def test_superseded_date_does_not_revive_with_complete_chain():
    # Separate correctness check, outside the two-document evaluation budget.
    docs = (OLD, NEW, revoke("R", "B", receipt=11, effect=12))
    assert resolve(docs, D(11), D(11)) == ON_24
    assert resolve(docs, D(12), D(12)) == REVOKED


if __name__ == "__main__":
    test_mam_temporal_reader_contract()
    rows = report()
    visible = [(case, base, candidate) for case, base, candidate in rows if not case.blind_spot]
    print(json.dumps({"visible_cases": len(visible),
                      "control_hits": sum(b == c.expected for c, b, _ in visible),
                      "temporal_hits": sum(t == c.expected for c, _, t in visible),
                      "gains": sum(b != c.expected and t == c.expected for c, b, t in visible),
                      "losses": sum(b == c.expected and t != c.expected for c, b, t in visible),
                      "stale_active_when_revoked": [sum(r[i][0] == "active" and r[0].expected == REVOKED
                                                        for r in visible) for i in (1, 2)],
                      "blind_spots": [c.name for c, _, _ in rows if c.blind_spot]}))
