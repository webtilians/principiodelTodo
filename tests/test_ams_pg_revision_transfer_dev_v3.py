from observatory.ams_pg_revision_transfer_dev import evaluate


def test_transfer_does_not_justify_linked_expansion():
    result = evaluate()
    for cap in (355, 525):
        resident = result[cap, "resident", "single"]
        fetch = result[cap, "fetch", "single"]
        assert (resident["evidence"], fetch["evidence"], fetch["reads"]) == (24, 16, 8)
        assert result[cap, "cover5", "mixed"]["evidence"] > result[cap, "resident", "mixed"]["evidence"]
        assert result[cap, "fetch", "mixed"]["evidence"] == result[cap, "resident", "mixed"]["evidence"]
    assert result[355, "resident", "mixed"]["feasible"] == 0
    assert result[525, "resident", "mixed"]["feasible"] == 32
