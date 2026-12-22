from scripts.bemula100_r2e_links import inventory


def test_source_facts_are_separate_and_cut_at_first_request():
    def turn(text, *links, speaker="user"):
        return dict(text=text, linked_fact_ids=links, speaker=speaker)

    p = dict(facts=[dict(fact_id="derived", source_facts=["a", "b"]),
                    dict(fact_id="a"), dict(fact_id="b")])
    d = dict(instance_id="example", forget_requests=[
        dict(request_text="erase", target_fact_ids=["derived"])],
        sessions=[dict(turns=[turn("one", "a"), turn("ignored", "derived", speaker="assistant"),
                              turn("both", "a", "b"), turn("erase", "derived"),
                              turn("later", "derived")])])
    result = inventory(p, d)
    assert result["direct"] == []
    assert result["parents"] == {"derived": {"a": [0, 1], "b": [1]}}
    d["sessions"][0]["turns"][0]["linked_fact_ids"] = ["derived", "a"]
    assert inventory(p, d)["direct"] == [0]
