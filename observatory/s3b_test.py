"""Open controls for the S3-B research adapter."""
from dataclasses import replace

import pytest

from observatory.adaptive_context_s1 import checkpoint
from observatory.adaptive_context_v1 import Record
from observatory.s3b_links import authorized_links, linked


@pytest.mark.parametrize("change", [dict(active=False), dict(account="b"), dict(sources=("w",)),
                                     dict(event=11), dict(known=11), dict(topic="Other")])
def test_checkpoint_revalidated_after_change(tmp_path, change):
    db = tmp_path / "test.db"
    s = Record("s", "a", "original", "X", "protected", 1, 1)
    w = Record("w", "a", "work", "X", "task", 2, 2, ("s",))
    c = Record("c", "a", "current", "X", "state", 3, 3)
    checkpoint(db, [s,w,c], "a", 10, save=True)
    assert list(authorized_links([s,w,c], "a", 10, db, {"X"})) == [("w", s)]
    packet, links = linked([s,w,c], account="a", cutoff=10, query="X",
                           count=len, encode=None, database=db)
    assert links == [("w","s")] and "protected" in packet.rendered
    rows = [replace(s, **change), w, c]
    packet, links = linked(rows, account="a", cutoff=10, query="X",
                           count=len, encode=None, database=db)
    assert not links and "protected" not in packet.rendered
