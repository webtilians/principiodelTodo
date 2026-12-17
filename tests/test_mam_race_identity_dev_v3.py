from observatory.mam_race_identity_dev import CAP, DOCS, evaluate, evidence_key


def test_race_identity_uses_fields_not_date_or_shared_document_id():
    records = {d.key: d for d in DOCS}
    current = records["adesp-875"]
    june = records["esmtb-junio"]
    assert current.signature == june.signature and current.day != june.day
    assert evidence_key(current) != evidence_key(june)
    assert evidence_key(current) == evidence_key(records["adesp-agenda"])
    for key in ("club-2026", "adesp-872", "adesp-871"):
        assert records[key].signature != current.signature


def test_source_pair_and_category_are_preserved_under_equal_limits():
    rows = evaluate()
    assert len(rows) == 36
    records = {d.key: d for d in DOCS}
    for row in rows:
        ids = [e["id"] for e in row["evidence"]]
        assert len(ids) <= 2 and row["bytes"] <= CAP and row["calls"] == 2
        assert len(set(evidence_key(records[i]) for i in ids)) == len(ids)
        if row["query"].startswith("fecha"):
            assert len(ids) == 2 and {records[i].publisher for i in ids} == {"adesp", "esmtb"}
            assert row["dates"] == {"provisional": "2027-05-09", "prensa de junio": "2027-05-30"}
            assert not row["verified_supersession"]
        elif row["query"] == "master-2027":
            assert "club-2026" not in ids
            assert set(ids) & {"adesp-875", "adesp-agenda"}
            assert row["master40"] == "unverified"
        else:
            assert ids == ["club-2026"]
            assert row["master40"] == "verified-present"


def test_relations_do_not_claim_a_gain_over_scope_filtered_hybrid():
    rows = {(r["query"], r["k"], r["arm"]): r for r in evaluate()}
    for (query, k, arm), row in rows.items():
        if arm == "relations":
            assert row["second"] == rows[query, k, "hybrid-filtered"]["second"]
