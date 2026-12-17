from observatory.mam_boe_identity_dev import evaluate


def test_publication_identity_is_not_the_family_or_the_url():
    data = evaluate()
    assert data["arms"]["two_level"] == {"exact": 306, "collapsed_corrections": 0, "temporal_exact": 12}
    assert data["arms"]["family"]["collapsed_corrections"] == 54
    assert data["arms"]["url"]["exact"] < data["arms"]["id"]["exact"] < data["arms"]["two_level"]["exact"]
