from observatory.ams_delayed_write_budget_dev import Packet
from observatory.ams_lossless_write_dev import frame, raw, select, unframe


def test_lossless_archive_and_retained_source_identity():
    rows = (Packet("a", "1", "source 1", "misma descripción"),
            Packet("b", "2", "source 2", "misma descripción"))
    assert unframe(frame(rows)) == raw(rows)
    assert select(rows, len(frame(rows)), "frame-four")[0] == rows
    assert select(rows, len(frame(rows))-1, "frame-four")[0] == ()
    assert select(rows, len(raw(rows)), "raw-fit")[0] == rows
