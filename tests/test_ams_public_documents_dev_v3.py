from observatory.ams_public_documents_dev import evaluate


def test_public_document_probe_separates_search_loss_from_packet_loss():
    rows = {(r["query"], r["k"], r["budget"], r["arm"]): r for r in evaluate()}
    for arm in ("hybrid", "hybrid_group_ids"):
        small = rows["history", 3, 390, arm]
        deeper = rows["history", 5, 390, arm]
        assert small["absent_at_search"] == ["old"]
        assert small["lost_at_packing"] == []
        assert deeper["absent_at_search"] == []
        assert deeper["lost_at_packing"] == ["old"]


def test_public_mirror_is_not_a_second_piece_of_evidence():
    rows = {(r["query"], r["k"], r["budget"], r["arm"]): r for r in evaluate()}
    baseline = rows["deadline", 5, 390, "hybrid"]
    grouped = rows["deadline", 5, 390, "hybrid_group_ids"]
    assert grouped["ranked"] == baseline["ranked"]
    assert {"official-page", "official-copy"} <= set(grouped["ids"])
    assert grouped["kept"] == baseline["kept"] == ["current"]
    assert grouped["bytes"] < baseline["bytes"]
