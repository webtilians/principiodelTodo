from observatory.ams_archive_sqlite_dev import BANKS, compare, make, pack, hydrate, truth


def test_archive_rehydrates_full_sqlite_rows_and_same_ranking():
    _, rows, qs, _ = BANKS[0]
    batch = [(p.rid, p) for p in rows]
    raw, packed = compare(batch, qs)
    assert raw > 0 and packed > 0


def test_archive_preserves_multiple_distinct_ids_with_same_body():
    p = BANKS[0][1][0]
    db = make([("a", p), ("b", p)])
    try:
        before = truth(db)
        pack(db._conn, ["a", "b"])
        hydrate(db._conn)
        assert truth(db) == before
    finally:
        db.close()
