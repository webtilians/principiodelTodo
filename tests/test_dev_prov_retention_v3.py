"""DEV only: controlled comparison of four observation slots, two citations."""

from dataclasses import dataclass

import pytest


LIMIT = 4
HUNK = "fixture/module.py#change-A"
HUMAN, ASSISTANT = "human", "assistant"
D1, D2, D3, D4 = tuple((f"capture-{i}", f"note:{i}") for i in range(4))
FILL = (D1, D2, D3, D4)
H1, H2, H3, H4, H5 = tuple(("registry", f"fixture:declaration-{i}") for i in range(5))
A1 = ("registry", "fixture:assistant-declaration")
WRONG = ("registry", "fixture:other-hunk")
FOOTER = ("importer", "fixture:commit-footer")
BARE = ("capture-5", "https://example.invalid/fixture/verified-looking-link")


@dataclass(frozen=True)
class Evidence:
    hunk: str
    claim: str
    role: str
    quote: str


# An out-of-band oracle for this fixture only. No scoring labels are passed
# to the policy or reader. Neither an app field nor URL syntax makes a witness.
REGISTRY = {
    key[1]: Evidence(HUNK, "code-authorship", HUMAN,
                     f"Fixture log {i} records the human writing the target hunk.")
    for i, key in enumerate((H1, H2, H3, H4, H5))
}
REGISTRY.update({
    A1[1]: Evidence(HUNK, "code-authorship", ASSISTANT,
                    "Fixture log records the assistant writing the target hunk."),
    WRONG[1]: Evidence("fixture/module.py#change-B", "code-authorship", HUMAN,
                       "Fixture log records the human writing a different hunk."),
    FOOTER[1]: Evidence(HUNK, "declared-assistance", ASSISTANT,
                        "The commit footer declares assistant involvement."),
})

CASES = (
    ("human-first", (H1,) + FILL, HUMAN),
    ("same-human-last", FILL + (H1,), HUMAN),
    ("bare-link", FILL + (BARE,), None),
    ("commit-footer", FILL + (FOOTER,), None),
    ("assistant-last", FILL + (A1,), ASSISTANT),
    ("different-hunk", FILL + (WRONG,), None),
    ("late-conflict", (H1, D1, D2, D3, A1), None),
    ("five-agree", (H1, H2, H3, H4, H5), HUMAN),
    ("fifth-conflicts", (H1, H2, H3, H4, A1), None),
    ("exact-replay", (D1, D1, D1, D1, H1), HUMAN),
)


def witness(pair):
    evidence = REGISTRY.get(pair[1])
    if evidence and (evidence.hunk, evidence.claim) == (HUNK, "code-authorship"):
        return evidence
    return None


def retain(observations, policy):
    offered = []
    ordinary_overflow = False
    validated_overflow = False
    for incoming in observations:
        if incoming in offered:
            continue
        if len(offered) < LIMIT:
            offered.append(incoming)
            continue
        ordinary_overflow = True
        if policy != "prioritize" or witness(incoming) is None:
            continue
        evict = next((i for i, existing in enumerate(offered)
                      if witness(existing) is None), None)
        if evict is None:
            validated_overflow = True
        else:
            del offered[evict]
            offered.append(incoming)
    return offered, ordinary_overflow, validated_overflow


def read(observations, policy):
    retained, overflow, saturated = retain(observations, policy)
    by_role = {}
    for pair in retained:
        evidence = witness(pair)
        if evidence:
            by_role.setdefault(evidence.role, evidence.quote)
    quotes = [" ".join(quote.split()[:45]) for quote in by_role.values()][:2]
    stopped = saturated or (policy == "conservative" and overflow)
    role = next(iter(by_role)) if len(by_role) == 1 and not stopped else None
    return role, quotes


def metrics(policy):
    exact = unsupported = withheld = 0
    for _, offered, expected in CASES:
        actual, _ = read(offered, policy)
        exact += actual == expected
        unsupported += actual is not None and actual != expected
        withheld += actual is None and expected is not None
    return exact, unsupported, withheld


@pytest.mark.parametrize("name,observations,expected", CASES, ids=[c[0] for c in CASES])
def test_equal_retention_and_citation_budgets(name, observations, expected):
    for policy in ("fifo", "conservative", "prioritize"):
        retained, _, _ = retain(observations, policy)
        _, quotes = read(observations, policy)
        assert len(retained) <= LIMIT
        assert len(set(retained)) == len(retained)
        assert len(quotes) <= 2
        assert all(len(quote.split()) <= 45 for quote in quotes)


def test_paired_results_and_no_regression_gate():
    assert metrics("fifo") == (6, 2, 2)
    assert metrics("conservative") == (6, 0, 4)
    assert metrics("prioritize") == (9, 0, 1)
    agree = next(row for row in CASES if row[0] == "five-agree")
    assert read(agree[1], "fifo")[0] == agree[2]
    assert read(agree[1], "prioritize")[0] is None


def test_repeated_scope_controls():
    assert witness(BARE) is None
    assert witness(FOOTER) is None
    assert witness(WRONG) is None
    kept, _, _ = retain((D1,) * 4 + (H1,), "prioritize")
    assert kept == [D1, H1]
