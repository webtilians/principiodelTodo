"""DEV-only: the same two retrieved memories, with or without time precision."""
import json
import re
from datetime import datetime

import pytest

pytest.importorskip("mcp.server.mcpserver")

from src.infinito3 import mcp_server
from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401

DAY = "2026-07-14"
NEXT = "2026-07-15"
PROJECT = "Cobalto"
QUOTES = {
    "A": "La revisión de Cobalto queda para el martes.",
    "B": "La revisión de Cobalto queda para el jueves.",
}
ENTRY = re.compile(r'^\[([a-f0-9-]{36})\] \(([^,\n]+),[^\n]*?\) "([^\n]+)"$', re.M)


def stamp(hhmm, day=DAY):
    return day + "T" + hhmm


EARLY, LATE = stamp("09:00Z"), stamp("17:00Z")
MID = stamp("12:00Z")
OFFSET, UTC = stamp("12:30+02:00"), stamp("11:00Z")

CASES = [
    ("current-aligned", EARLY, LATE, None, "B"),
    ("current-late-ingestion", LATE, EARLY, None, "A"),
    ("as-of-aligned", EARLY, LATE, MID, "A"),
    ("as-of-late-ingestion", LATE, EARLY, MID, "B"),
    ("offset-current", OFFSET, UTC, None, "B"),
    ("offset-as-of", OFFSET, UTC, stamp("10:45Z"), "A"),
    ("offset-midnight", stamp("23:40-02:00"), stamp("00:30Z", NEXT), None, "A"),
    ("none-yet", EARLY, LATE, stamp("08:00Z"), "none"),
    ("precision-missing", DAY, DAY, MID, "unknown"),
    ("distinct-days", DAY, NEXT, None, "B"),
    ("same-instant", OFFSET, stamp("10:30Z"), None, "unknown"),
]


def instant(value):
    # Accept only demonstrably offset-aware values; bare dates are not midnight.
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.utcoffset() is not None else None


def read(rows, as_of, *, cautious=False):
    clocks = [(instant(value), quote) for _, value, quote in rows]
    if all(time is not None for time, _ in clocks):
        eligible = [(time, quote) for time, quote in clocks
                    if as_of is None or time <= instant(as_of)]
        if not eligible:
            return "none"
        last = max(time for time, _ in eligible)
        chosen = [quote for time, quote in eligible if time == last]
        if len(chosen) > 1:
            return "unknown"
        answer = chosen[0]
    elif as_of is not None:
        return "unknown"
    else:
        days = {value[:10] for _, value, _ in rows}
        if len(days) == 1 and cautious:
            return "unknown"
        answer = max(enumerate(rows), key=lambda row: (row[1][1][:10], row[0]))[1][2]
    return next(label for label, quote in QUOTES.items() if quote == answer)


@pytest.mark.parametrize(("case", "first", "second", "as_of", "gold"), CASES,
                         ids=[row[0] for row in CASES])
def test_same_two_quotes_with_and_without_intraday_precision(
        server, monkeypatch, case, first, second, as_of, gold):  # noqa: F811
    base, _, _ = server
    original = mcp_server._line
    projected = False

    def render(record, cut=None):
        line = original(record, cut)
        written = record.metadata.get("said_at")
        if projected and written and instant(written) is not None:
            prefix = f"[{record.id}] ("
            line = prefix + written + line[len(prefix) + 10:]
        return line

    monkeypatch.setattr(mcp_server, "_line", render)
    recall = ("recall", {"query": "revisión de Cobalto", "project": PROJECT,
                         "limit": 2, "max_chars": 1000})
    name = "democobalto"
    write = [("remember", {"statement": QUOTES[label], "date": date,
                           "project": PROJECT, "kind": "decision"})
             for label, date in (("A", first), ("B", second))]
    emitted, _, _ = app_session(base, write, mode="signup", name=name)
    ids = [re.search(r"^Remembered as ([a-f0-9-]{36})", answer)[1] for answer in emitted]
    assert len(set(ids)) == 2
    exact = [("get_memory", {"memory_id": i}) for i in ids]
    stock, a, b = app_session(base, [recall] + exact, name=name)[0]
    for raw, i, label, date in zip((a, b), ids, ("A", "B"), (first, second)):
        result = json.loads(raw)
        assert result["found"]
        row = result["memory"]
        assert (row["id"], row["content"], row["date"]) == (i, QUOTES[label], date[:10])
        assert not any(key in row for key in ("said_at", "created_at", "effective_at"))

    projected = True
    (candidate,), _, _ = app_session(base, [recall], name=name)
    baseline_rows, candidate_rows = ENTRY.findall(stock), ENTRY.findall(candidate)
    assert [i for i, _, _ in baseline_rows] == [i for i, _, _ in candidate_rows]
    assert set(i for i, _, _ in candidate_rows) == set(ids)
    assert [quote for _, _, quote in baseline_rows] == [quote for _, _, quote in candidate_rows]
    assert all(len(quote.split()) <= 45 for _, _, quote in candidate_rows)
    assert len(stock) <= 1000 and len(candidate) <= 1000
    # These opposite-gold histories have indistinguishable stock payloads
    # once opaque IDs are removed, not just equal day fields.
    if case in {"current-aligned", "current-late-ingestion", "as-of-aligned", "as-of-late-ingestion"}:
        assert [row[1:] for row in baseline_rows] == [(DAY, QUOTES["A"]), (DAY, QUOTES["B"])]
    arms = [read(baseline_rows, as_of), read(baseline_rows, as_of, cautious=True),
            read(candidate_rows, as_of)]
    print("MAM", case, gold, *arms, len(stock), len(candidate))
    if case == "current-aligned":
        answers = app_session(base, exact, mode="signup", name="cobaltoother")[0]
        assert not any(json.loads(value)["found"] for value in answers)
    assert arms[2] == gold
