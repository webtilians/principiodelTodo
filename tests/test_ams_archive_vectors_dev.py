from observatory.ams_archive_sqlite_dev import BANKS, make, truth
from observatory.ams_archive_vectors_dev import compare, transcode


def test_reversible_vector_json_including_storage_type():
    _, rows, qs, _ = BANKS[0]
    batch = [(p.rid, p) for p in rows]
    db = make(batch)
    try:
        prior = truth(db)
        transcode(db._conn, True)
        assert db._conn.execute("SELECT DISTINCT typeof(embedding_json) FROM memories").fetchone()[0] == "blob"
        transcode(db._conn, False)
        assert prior == truth(db)
    finally:
        db.close()
    assert compare(batch, qs)[0] > 0
