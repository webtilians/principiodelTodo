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


def test_exact_scope_does_not_guess_at_short_versions_or_cross_version_questions():
    from observatory.mam_release_dependencies_dev import single_exact_version

    assert single_exact_version("¿Qué pasó con Ubuntu 24.04.2?") == "24.04.2"
    assert single_exact_version("Necesito un dato de Ubuntu 24.04.2.") == "24.04.2"
    assert single_exact_version("Ubuntu 24.04.20") == "24.04.20"
    for query in ("Ubuntu Noble", "Ubuntu 24.04", "Ubuntu 24.04.2.1",
                  "Ubuntu 24.04.2-rc", "Ubuntu 22.04 y 24.04.2",
                  "Ubuntu 26.04 y 24.04.2", "Ubuntu 24.04.1 y 24.04.2"):
        assert single_exact_version(query) is None


def test_exact_version_for_local_questions_fixes_shared_miss_without_extra_calls():
    all_rows = {mode: {(r["query"], r["k"], r["arm"]): r for r in evaluate(first_scope=mode)}
                for mode in ("global", "exact", "exact-local-only")}
    for arm in ("hybrid-expanded", "typed-link", "metadata-scan"):
        root = ("noble2", 2, arm)
        assert all_rows["global"][root]["status"] == "insufficient"
        local = all_rows["exact-local-only"][root]
        assert local["route"] == "24.04.2"
        assert [e["id"] for e in local["evidence"]] == ["noble2-delay"]
        per_arm = {mode: [r for key, r in rows.items() if key[-1] == arm]
                   for mode, rows in all_rows.items()}
        assert [sum(r["calls"] for r in per_arm[m]) for m in per_arm] == [26, 30, 26]
        for (case, k, case_arm), value in all_rows["global"].items():
            if case_arm == arm and (case, k) != ("noble2", 2):
                new = all_rows["exact-local-only"][case, k, arm]
                assert value["status"] == new["status"] and value["evidence"] == new["evidence"]
                if case.startswith("chain"):
                    assert new["route"] == "global"
