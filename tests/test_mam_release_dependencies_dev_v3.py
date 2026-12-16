from dataclasses import replace

from observatory.mam_release_dependencies_dev import MAX_BYTES, PAGES, dependency, evaluate


def test_only_explicit_same_field_link_can_supply_an_earlier_reason():
    docs = {p.id: p for p in PAGES}
    jammy = docs["jammy-delay"]
    assert dependency(jammy) == "24.04.1"
    assert dependency(replace(jammy, excerpt="Ubuntu 24.04.1 se publicó el mismo día previsto.")) is None
    assert dependency(replace(jammy, excerpt=jammy.excerpt + " " + jammy.excerpt)) is None
    assert dependency(replace(jammy, title=docs["jammy-launched"].title)) is None
    assert dependency(docs["noble-upgrade"]) is None


def test_typed_lookup_recovers_chain_not_a_different_phase_or_version():
    rows = {(r["query"], r["k"], r["arm"]): r for r in evaluate()}
    assert len(rows) == 72
    for (name, k, arm), value in rows.items():
        evidence = [e["id"] for e in value["evidence"]]
        assert value["calls"] <= 2 and value["bytes"] <= MAX_BYTES and len(evidence) <= 2
        if name in {"reopen-before", "chain-before"}:
            assert not evidence and value["status"] == "insufficient"
        if name == "noble-actual":
            assert evidence == ["noble-launched"]
        if name == "reopen":
            assert evidence == ["noble-upgrade"]
        if name == "chain-after":
            if arm == "hybrid-expanded" and k < 5:
                assert evidence == ["jammy-delay"] and value["status"] == "partial"
            else:
                assert evidence == ["jammy-delay", "noble-delay"] and value["chain"]
        if arm == "typed-link":
            assert value["evidence"] == rows[name, k, "metadata-scan"]["evidence"]
    for arm in ("hybrid-expanded", "typed-link", "metadata-scan"):
        assert rows["noble2", 2, arm]["status"] == "insufficient"
        assert rows["noble2", 5, arm]["evidence"][0]["id"] == "noble2-delay"
